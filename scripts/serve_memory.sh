#!/usr/bin/env bash
# Serve MeMo's MuSiQue memory with llama.cpp (Metal on Apple Silicon), OpenAI-compatible:
#   POST http://localhost:8081/v1/chat/completions
# Runs in the foreground; stop with Ctrl-C. Model: scripts/download_models.sh.
#
# The memory is a small model (Qwen2.5-1.5B) fine-tuned by MeMo's authors on question–answer
# pairs about the corpus; MeMo's executive asks it sub-questions instead of searching
# documents. Served in bfloat16, the authors' exact weights (as they served it with vLLM);
# scripts/check_memory_fidelity.py compares it with the original implementation.
#
# --jinja: use the model's own chat template (Qwen2.5's, which adds its default system
# prompt), as vLLM did for the authors; llama.cpp's built-in template would differ.
# Sizing (Mac with 8 GB): MeMo's prompt to the memory is ~130 tokens + a sub-question, and the
# reply is capped at 512 tokens. 8 slots × 1,024 tokens; KV cache ~230 MB, weights 3.6 GB
# (Q8_0: 1.9 GB, for when it must share memory with the RAG servers).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# MEMORY_GGUF: another conversion in models/memo-official/ (memo-official-q8_0.gguf).
MODEL="$ROOT/models/memo-official/${MEMORY_GGUF:-memo-official-bf16.gguf}"
PORT="${MEMORY_PORT:-8081}"

[[ -f "$MODEL" ]] || { echo "missing $MODEL: run scripts/download_models.sh" >&2; exit 1; }

exec llama-server \
  -m "$MODEL" \
  --alias memo-official \
  --jinja \
  -c 8192 -np 8 \
  -ngl 99 \
  --host 127.0.0.1 --port "$PORT"
