#!/usr/bin/env bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

CTX=64536
PORT=8000

# OpenAI-compatible server
./llama.cpp/build/bin/llama-server \
  -hf Qwen/Qwen3-Coder-Next-GGUF:Q4_K_M \
  --host 0.0.0.0 \
  --port ${PORT} \
  -c ${CTX} \
  --jinja
