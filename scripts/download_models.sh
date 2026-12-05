#!/usr/bin/env bash
# Download the local retrieval models (GGUF, for llama.cpp) into models/, pinned by revision.
# Needs the Hugging Face CLI: pip install -U huggingface_hub  (provides `hf`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Qwen3-Embedding-0.6B, official GGUF from Qwen. f16 = closest to the original weights
# (checked against them by scripts/check_embedding_fidelity.py).
hf download Qwen/Qwen3-Embedding-0.6B-GGUF Qwen3-Embedding-0.6B-f16.gguf \
  --revision 370f27d7550e0def9b39c1f16d3fbaa13aa67728 \
  --local-dir models/qwen3-embedding-0.6b

# bge-reranker-v2-m3 (BAAI), converted to GGUF here from BAAI's official weights with
# llama.cpp's own converter, at the commit of the llama.cpp build we serve with (b1b770d).
# Why not a ready-made GGUF: the most used one (gpustack/bge-reranker-v2-m3-GGUF) failed
# scripts/check_reranker_fidelity.py (same top-5 as the original on only 70 % of questions);
# this conversion passes (100 %, max score difference 0.05). f16 = f32 results, half the size.
RERANKER="models/bge-reranker-v2-m3-ours/bge-reranker-v2-m3-f16.gguf"
if [[ ! -f "$RERANKER" ]]; then
  hf download BAAI/bge-reranker-v2-m3 \
    --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e \
    --include "*.json" "*.safetensors" "sentencepiece.bpe.model" \
    --local-dir models/bge-reranker-v2-m3-hf
  LLAMA_CPP=b1b770d90d94cad9e9ea5b993bdbc383a522fb28
  SRC="$(mktemp -d)"
  trap 'rm -rf "$SRC"' EXIT
  curl -sL "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_CPP.tar.gz" \
    | tar xz -C "$SRC" --strip-components=1 \
        "llama.cpp-$LLAMA_CPP/convert_hf_to_gguf.py" "llama.cpp-$LLAMA_CPP/gguf-py" "llama.cpp-$LLAMA_CPP/conversion"
  mkdir -p "$(dirname "$RERANKER")"
  uv run --no-project --python 3.12 \
    --with "torch>=2.4" --with "transformers>=4.45" --with sentencepiece \
    --with protobuf --with numpy --with safetensors \
    python "$SRC/convert_hf_to_gguf.py" models/bge-reranker-v2-m3-hf \
      --outtype f16 --outfile "$RERANKER"
  rm -rf models/bge-reranker-v2-m3-hf   # original weights only needed for the conversion
fi

# MeMo's memory for MuSiQue (Glow-AI): Qwen2.5-1.5B-Instruct fully fine-tuned on their
# synthetic QA pairs, at the epoch they report. Not their LoRA memory, which scores ~11 points
# lower in the paper (arXiv 2605.15156, Table 20). Converted here with the same llama.cpp
# converter as the reranker: BF16 (the authors' exact weights, used for the runs) and Q8_0
# (half the memory, for the latency session if BF16 does not fit next to the RAG servers).
# The original weights stay in models/memo-official-hf for scripts/check_memory_fidelity.py
# (3.6 GB, delete after).
MEMORY="models/memo-official/memo-official-bf16.gguf"
if [[ ! -f "$MEMORY" ]]; then
  hf download Glow-AI/QWEN2.5-1.5b_instruct-MSQ1000_step1-5_with_N_neg_batchsize256_best_epoch \
    --revision 48bc49c6d0dd992fa22d96de14b99c11351d6392 \
    --local-dir models/memo-official-hf
  LLAMA_CPP=b1b770d90d94cad9e9ea5b993bdbc383a522fb28
  SRC="$(mktemp -d)"
  trap 'rm -rf "$SRC"' EXIT
  curl -sL "https://github.com/ggml-org/llama.cpp/archive/$LLAMA_CPP.tar.gz" \
    | tar xz -C "$SRC" --strip-components=1 \
        "llama.cpp-$LLAMA_CPP/convert_hf_to_gguf.py" "llama.cpp-$LLAMA_CPP/gguf-py" "llama.cpp-$LLAMA_CPP/conversion"
  mkdir -p "$(dirname "$MEMORY")"
  uv run --no-project --python 3.12 \
    --with "torch>=2.4" --with "transformers>=4.45" --with sentencepiece \
    --with protobuf --with numpy --with safetensors \
    python "$SRC/convert_hf_to_gguf.py" models/memo-official-hf \
      --outtype bf16 --outfile "$MEMORY"
  uv run --no-project --python 3.12 \
    --with "torch>=2.4" --with "transformers>=4.45" --with sentencepiece \
    --with protobuf --with numpy --with safetensors \
    python "$SRC/convert_hf_to_gguf.py" models/memo-official-hf \
      --outtype q8_0 --outfile "models/memo-official/memo-official-q8_0.gguf"
fi

ls -lh models/*/*.gguf
