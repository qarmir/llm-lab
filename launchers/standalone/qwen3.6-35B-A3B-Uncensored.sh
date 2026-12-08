#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

./llama.cpp/build/bin/llama-server \
  -hf HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive:Q4_K_M \
  --jinja \
  -c 131072 \
  -ngl 99 \
  --host 0.0.0.0 \
  --port 8000
