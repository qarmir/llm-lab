#!/bin/bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

# Conservative long-context variant based on qwen3.6-35B.sh.
# The previous 262144-token attempt reported an estimated fit around 203312
# tokens without KV offload, so this script targets 200000 as a safer baseline.

vllm serve Qwen/Qwen3.6-35B-A3B \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 200000 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 16536 \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --disable-log-stats \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --cpu-offload-gb 14
