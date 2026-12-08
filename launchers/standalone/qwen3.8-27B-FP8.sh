#!/bin/bash
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"

# Keep CUDA graph profiling from reserving ~1.5 GiB that we need for the 262K KV cache.
export VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0

# Qwen3.8 27B fast long-context launch.
# Docs/recipe notes:
# - Qwen3.8-27B native context: 262144 tokens.
# - FP8 checkpoint is intended for vLLM and should be faster/lighter than BF16.
# - vLLM recipe uses --max-model-len 262144 and --kv-cache-dtype fp8.
#
# Local machine:
# - 2x RTX 3090, so tensor parallel is 2 here (recipe TP4 is for larger GPU trays).
# - Thinking is disabled by default for speed/direct answers, matching the old qwen3.6 200K script.

vllm serve Qwen/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 --port 8000 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 160000 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking": false, "preserve_thinking": false}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
  #--disable-log-stats
