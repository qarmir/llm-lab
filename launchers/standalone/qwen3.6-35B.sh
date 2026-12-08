#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"
vllm serve Qwen/Qwen3.6-35B-A3B \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 131072 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 16536 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --disable-log-stats \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --cpu-offload-gb 14 \
  #--language-model-only

#vllm serve Qwen/Qwen3.6-35B-A3B \
#  --tensor-parallel-size 2 \
#  --host 0.0.0.0 --port 8000 \
#  --gpu-memory-utilization 0.97 \
#  --max-model-len 256000 \
#  --max-num-seqs 1 \
#  --max-num-batched-tokens 16536 \
#  --enable-chunked-prefill \
#  --enable-auto-tool-choice \
#  --tool-call-parser hermes \
#  --reasoning-parser qwen3 \
#  --cpu-offload-gb 14 \
#  --use-v2-block-manager
