#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"
vllm serve Qwen/Qwen3.6-27B-FP8 \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 131072 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes \
  --disable-log-stats \
  --reasoning-parser qwen3
  #--cpu-offload-gb 12
  #--language-model-only
