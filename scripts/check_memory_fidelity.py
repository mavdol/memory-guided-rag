# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers>=4.57", "torch>=2.4", "accelerate>=1"]
# ///
"""Check that the llama.cpp memory server reproduces MeMo's original memory model.

    scripts/serve_memory.sh                       # in another terminal
    uv run scripts/check_memory_fidelity.py       # 1. records the server's greedy replies
    # stop the server (one heavy model at a time on an 8 GB Mac), then:
    uv run scripts/check_memory_fidelity.py       # 2. checks them against the original weights

Another conversion: MEMORY_GGUF=memo-official-q8_0.gguf for both the server and the check.

MeMo's MuSiQue memory (Qwen2.5-1.5B fully fine-tuned by the authors) is served from our GGUF
conversion (scripts/download_models.sh). The authors served it with vLLM in bfloat16. We test
it on questions the memory was trained on, wrapped in the prompt MeMo's protocol sends:
  1. the server's chat template gives the same prompt text and tokens as the original
     tokenizer (100 %);
  2. teacher forcing: the original model (transformers, bfloat16, CPU) reads each prompt +
     the server's greedy reply in one pass; at every reply position its top token should be
     the token the server produced. All positions agree = the original model would have
     written exactly the same reply. Pass: ≥ 90 % of replies identical, and where one
     diverges, the two top tokens were a near tie for the original (gap < 1 logit), i.e. a
     rounding difference, not a different model.
Greedy decoding, no repetition penalty: only the weights and the arithmetic differ.

Result (4 Dec): prompts identical 40/40; identical replies 34/40 for BF16 and for Q8_0 alike,
every divergence a near tie of the original model (gap 0.00 in 5 of 6). The 90 % bar was set
before measuring and is too strict: the unquantized conversion misses it too, because the
original model often scores two tokens exactly equal in bfloat16 and different arithmetic
(CPU vs Metal) breaks such ties differently. The runs use BF16 (see the experiment plan).

Why teacher forcing: generating token by token in bfloat16 on a Mac CPU takes minutes per
reply (PyTorch has no fast bfloat16 path there); one forward pass per reply takes seconds.

Memory safety (8 GB Macs): the reference model runs on the CPU, never on the GPU (MPS), and
not while the server runs. GPU memory is wired (cannot be swapped); PyTorch on MPS next to a
llama.cpp server once froze an 8 GB Mac until the hardware watchdog rebooted it. Both steps
are cached in models/fidelity/; once the check passes, the original weights
(models/memo-official-hf) can be deleted.
"""

import hashlib
import json
import os
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "Glow-AI/QWEN2.5-1.5b_instruct-MSQ1000_step1-5_with_N_neg_batchsize256_best_epoch"
REVISION = "48bc49c6d0dd992fa22d96de14b99c11351d6392"
LOCAL = ROOT / "models" / "memo-official-hf"
QA_FILE = ROOT / "data/raw/memo/msq_subset1000_numsamplingepochs1_step1-5_with_N_neg_docs.json"
SERVER = os.environ.get("MEMO_OFFICIAL_BASE_URL", "http://localhost:8081/v1").removesuffix("/v1")
N_QUESTIONS, MAX_NEW_TOKENS, NEAR_TIE = 40, 256, 1.0


def memory_prompt(question: str) -> str:
    """MeMo's prompt to the memory, verbatim (indentation included): `prepare_prompt_for_checking_mem_knowledge`
    in data_synthesis_pipeline/model_utils.py of github.com/arunv3rma/MeMo @ a679d32."""
    return f"""Answer this question: {question}

    IMPORTANT: Only provide an answer if you are highly confident. If you have any doubt, it's better to say "I don't know" than to guess incorrectly.

    Return Strict JSON:
    {{
        "answer": "<your answer or 'I don't know'>",
        "reasoning": "<your thought process>"
    }}
    """


def load_sample() -> list[str]:
    """Training questions from MeMo's own QA file, both kinds (single-paragraph and cross-document)."""
    records = json.loads(QA_FILE.read_text())["qa_pairs_cache"]
    rng = random.Random(0)
    pairs = [(r.get("type", "surface"), p["question"]) for r in records if "error" not in r for p in r["qa_pairs"]]
    surface = [q for t, q in pairs if t == "surface"]
    crossdoc = [q for t, q in pairs if t == "crossdoc"]
    return rng.sample(surface, N_QUESTIONS // 2) + rng.sample(crossdoc, N_QUESTIONS // 2)


def post(path: str, body: dict) -> dict:
    req = urllib.request.Request(SERVER + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def cache_path(kind: str, inputs) -> Path:
    key = hashlib.sha256(json.dumps([REVISION, MAX_NEW_TOKENS, inputs]).encode()).hexdigest()[:16]
    return ROOT / "models" / "fidelity" / f"memory-{kind}-{key}.json"


def served(prompts: list[str], model_file: str) -> list[dict] | None:
    """Template, prompt tokens and greedy reply tokens of the server running `model_file`;
    cached per model file. None if not recorded yet and no such server."""
    cache = cache_path(f"served-{model_file}", prompts)
    if cache.exists():
        return json.loads(cache.read_text())
    try:
        props = json.load(urllib.request.urlopen(SERVER + "/props", timeout=5))
    except OSError:
        return None
    if Path(props["model_path"]).name != model_file:
        raise SystemExit(f"the server runs {Path(props['model_path']).name}, not {model_file} (MEMORY_GGUF)")
    out = []
    for prompt in prompts:
        template = post("/apply-template", {"messages": [{"role": "user", "content": prompt}]})["prompt"]
        tokens = post("/tokenize", {"content": template, "add_special": False, "parse_special": True})["tokens"]
        r = post("/completion", {
            "prompt": tokens, "n_predict": MAX_NEW_TOKENS, "temperature": 0.0, "top_k": 1,
            "repeat_penalty": 1.0, "return_tokens": True, "cache_prompt": False,
        })
        out.append({"template": template, "tokens": tokens, "reply_tokens": r["tokens"],
                    "reply": r["content"], "stop_type": r.get("stop_type")})
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"model_file": Path(props["model_path"]).name, "replies": out}, indent=1))
    return json.loads(cache.read_text())


def reference(prompts: list[str], srv: dict) -> list[dict]:
    """Per reply: the original model's template/tokens, and its top token + margin at every reply
    position, given the server's reply as context (teacher forcing). Cached."""
    cache = cache_path("reference", [prompts, srv])
    if cache.exists():
        return json.loads(cache.read_text())
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source = (str(LOCAL), {}) if LOCAL.exists() else (REPO, {"revision": REVISION})
    tok = AutoTokenizer.from_pretrained(source[0], **source[1])
    model = AutoModelForCausalLM.from_pretrained(source[0], dtype=torch.bfloat16, device_map="cpu", **source[1])
    eos = set(model.generation_config.eos_token_id or [])
    out = []
    for i, (prompt, s) in enumerate(zip(prompts, srv["replies"]), 1):
        template = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        tokens = tok(template).input_ids
        reply = s["reply_tokens"]
        ids = torch.tensor([s["tokens"] + reply])
        with torch.no_grad():
            logits = model(ids).logits[0, len(s["tokens"]) - 1:].float()  # predicts reply[0], reply[1], …, then the token after
        top2 = logits.topk(2, dim=-1)
        top, margin = top2.indices[:, 0].tolist(), (top2.values[:, 0] - top2.values[:, 1]).tolist()
        # Every reply token must be the top prediction (llama.cpp returns the end token too); if
        # a reply stopped on an end token not in the list, the next position must predict one.
        ended = s["stop_type"] == "eos" and reply[-1] not in eos
        expected = reply + ([None] if ended else [])
        first_diff = next((j for j, t in enumerate(expected) if (top[j] not in eos if t is None else top[j] != t)), None)
        out.append({"template": template, "tokens": tokens, "first_diff": first_diff,
                    "margin_at_diff": None if first_diff is None else margin[first_diff],
                    "reference_token": None if first_diff is None else tok.decode([top[first_diff]]),
                    "served_token": None if first_diff is None or expected[first_diff] is None
                    else tok.decode([expected[first_diff]])})
        print(f"  reference {i}/{len(prompts)}", flush=True)
    cache.write_text(json.dumps(out, indent=1))
    return out


def main() -> int:
    prompts = [memory_prompt(q) for q in load_sample()]
    model_file = os.environ.get("MEMORY_GGUF", "memo-official-bf16.gguf")
    srv = served(prompts, model_file)
    if srv is None:
        print(f"no server at {SERVER} and no recorded replies: start scripts/serve_memory.sh and re-run")
        return 2
    try:
        urllib.request.urlopen(SERVER + "/health", timeout=2)
        print("server replies recorded; stop the server (one heavy model at a time), then re-run to compare")
        return 2
    except OSError:
        pass
    print(f"{len(prompts)} training questions; served by {srv['model_file']}")
    ref = reference(prompts, srv)

    n = len(prompts)
    same_template = sum(r["template"] == s["template"] for r, s in zip(ref, srv["replies"]))
    same_tokens = sum(r["tokens"] == s["tokens"] for r, s in zip(ref, srv["replies"]))
    identical = sum(r["first_diff"] is None for r in ref)
    diverged = [(r, s) for r, s in zip(ref, srv["replies"]) if r["first_diff"] is not None]
    near_ties = sum(r["margin_at_diff"] < NEAR_TIE for r, _ in diverged)
    for r, s in diverged:
        print(f"- diverges at reply token {r['first_diff']}: reference {r['reference_token']!r} vs served "
              f"{r['served_token']!r} (logit gap {r['margin_at_diff']:.2f}); served reply: {s['reply'][:120]!r}")
    truncated = sum(s["stop_type"] != "eos" for s in srv["replies"])
    checks = {
        f"same prompt text: {same_template}/{n}  (all)": same_template == n,
        f"same prompt tokens: {same_tokens}/{n}  (all)": same_tokens == n,
        f"identical greedy replies: {identical}/{n}  (≥ 90 %)": identical >= 0.9 * n,
        f"divergences that are near ties: {near_ties}/{len(diverged)}  (all)": near_ties == len(diverged),
    }
    print(f"replies cut at {MAX_NEW_TOKENS} tokens: {truncated}/{n}")
    for text, ok in checks.items():
        print(f"{text:60} {'ok' if ok else 'FAIL'}")
    passed = all(checks.values())
    print("PASS" if passed else "FAIL")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
