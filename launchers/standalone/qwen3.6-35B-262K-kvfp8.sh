#!/bin/bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

# Same model as qwen3.6-35B.sh, but with 262144-token context.
# The active quantization here is KV-cache quantization (--kv-cache-dtype fp8),
# which reduces long-context cache memory pressure without changing model weights.
#
# Weight quantization for the same HF model is intentionally NOT enabled here:
# vLLM weight quantization normally requires either quantized weights/config or
# a separately validated online quantization setup. If needed, test it as a
# separate script instead of mixing it into the long-context baseline.

vllm serve Qwen/Qwen3.6-35B-A3B \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 262144 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 16536 \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --kv-offloading-backend native \
  --kv-offloading-size 4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --disable-log-stats \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --cpu-offload-gb 14
