#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

export GGML_CUDA_P2P=1

./llama.cpp/build/bin/llama-server \
  -hf HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:Q4_K_M \
  --jinja \
  -c 131072 \
  -ngl 99 \
  --split-mode tensor \
  --flash-attn on \
  --host 0.0.0.0 \
  --port 8000
