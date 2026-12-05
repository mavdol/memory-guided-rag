"""Train our memory: Qwen2.5-1.5B-Instruct + LoRA on QA pairs whose answers name their sources.

    python train_memory.py --data data/memory_singledoc.jsonl --out runs/singledoc

Each example is one chat turn: the user asks MeMo's question, the assistant replies
{"answer": "<MeMo's answer text>", "sources": ["<paragraph ID>", ...]} (JSON). Our
memory-guided RAG then fetches those paragraphs and checks them before answering.

Recipe = MeMo's LoRA recipe for their 1.5B MuSiQue memory (github.com/arunv3rma/MeMo @ a679d32,
sft_training/run_sft_lora.sh and sft_lora_pipeline.py), so that our memory differs from their
LoRA memory only by the sources in its answers:
  LoRA r 8, alpha 16, dropout 0.05 on q/k/v/o/gate/up/down projections; 3 epochs; effective
  batch 256; AdamW (fused), learning rate 2e-4, constant after 5 % linear warmup, weight decay
  0.01, gradient clipping 1.0; bf16; no packing; loss on the assistant turn only (from the
  last "<|im_start|>assistant\\n", as their collator); Qwen's chat template (its default
  system prompt included, as theirs). One checkpoint per epoch (they report the best epoch,
  picked on the test questions; we pick on the tuning questions, 1–300).
Differences: one GPU instead of two (same effective batch through gradient accumulation);
PyTorch's SDPA attention instead of FlashAttention 2 (same maths, different kernel).

Memory (8 GB GPU): the loss is computed over a 152k-token vocabulary, so the logits of one
batch dominate; if CUDA runs out of memory, halve --batch and double --accum (the product
must stay 256).
"""

import argparse
import json
import platform
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
BASE_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
RESPONSE_TEMPLATE = "<|im_start|>assistant\n"


def load_examples(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def to_messages(ex: dict) -> list[dict]:
    reply = json.dumps({"answer": ex["answer"], "sources": ex["sources"]}, ensure_ascii=False)
    return [{"role": "user", "content": ex["question"]}, {"role": "assistant", "content": reply}]


class CompletionOnly:
    """Pads a batch; the loss covers only the assistant turn (from its last header on)."""

    def __init__(self, tok):
        self.pad = tok.pad_token_id
        self.header = tok.encode(RESPONSE_TEMPLATE, add_special_tokens=False)

    def __call__(self, features):
        n = max(len(f["input_ids"]) for f in features)
        ids = torch.full((len(features), n), self.pad)
        attn = torch.zeros((len(features), n), dtype=torch.long)
        labels = torch.full((len(features), n), -100)
        h = len(self.header)
        for i, f in enumerate(features):
            seq = f["input_ids"]
            ids[i, : len(seq)] = torch.tensor(seq)
            attn[i, : len(seq)] = 1
            start = next((j for j in range(len(seq) - h, -1, -1) if seq[j : j + h] == self.header), len(seq))
            labels[i, start : len(seq)] = torch.tensor(seq[start:])
        return {"input_ids": ids, "attention_mask": attn, "labels": labels}


class Progress(TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kw):
        if logs and "loss" in logs and state.max_steps:
            done = state.global_step / state.max_steps
            elapsed = time.time() - self.t0
            eta = elapsed / done - elapsed if done else 0
            print(f"step {state.global_step}/{state.max_steps}  loss {logs['loss']:.4f}  "
                  f"elapsed {elapsed/3600:.2f} h  remaining ~{eta/3600:.2f} h", flush=True)

    def on_train_begin(self, args, state, control, **kw):
        self.t0 = time.time()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16, help="per step on the GPU")
    ap.add_argument("--accum", type=int, default=16, help="steps per update; batch × accum = 256")
    ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint in --out")
    args = ap.parse_args()
    assert args.batch * args.accum == 256, "effective batch must stay 256 (MeMo's)"
    assert torch.cuda.is_available(), "no CUDA GPU visible to PyTorch"

    tok = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    examples = load_examples(args.data)
    texts = [tok.apply_chat_template(to_messages(ex), tokenize=False) for ex in examples]
    input_ids = tok(texts, add_special_tokens=False)["input_ids"]
    dataset = [{"input_ids": x} for x in input_ids]
    lengths = [len(x) for x in input_ids]
    print(f"{len(dataset)} examples, {sum(lengths)/1e6:.1f} M tokens per epoch, longest {max(lengths)}")
    random.Random(0).shuffle(dataset)  # the trainer shuffles too (seed 42); this only mixes kinds for logging

    model = AutoModelForCausalLM.from_pretrained(
        BASE, revision=BASE_REVISION, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()

    training = TrainingArguments(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accum,
        learning_rate=2e-4,
        lr_scheduler_type="constant_with_warmup",
        warmup_ratio=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=20,
        logging_first_step=True,
        save_strategy="epoch",
        save_only_model=False,  # optimizer state kept so an interrupted run can resume
        seed=42,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        report_to="none",
    )
    trainer = Trainer(model=model, args=training, train_dataset=dataset,
                      data_collator=CompletionOnly(tok), callbacks=[Progress()])
    t0 = time.time()
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    info = {
        "base": BASE, "base_revision": BASE_REVISION, "data": args.data.name,
        "examples": len(dataset), "tokens_per_epoch": sum(lengths), "epochs": args.epochs,
        "batch": args.batch, "accum": args.accum, "hours": round((time.time() - t0) / 3600, 2),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "platform": platform.platform(), "log": trainer.state.log_history,
    }
    (args.out / "run_info.json").write_text(json.dumps(info, indent=1))
    print(f"done in {info['hours']} h; checkpoints (one per epoch) in {args.out}")


if __name__ == "__main__":
    main()
