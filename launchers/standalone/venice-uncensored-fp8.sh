#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh" || exit 1

# Approved alternative to the README-only dphn repository.
# BF16 weights and KV cache, no quantization. Offload up to 6 GiB per GPU
# to leave room for the 32K context and runtime buffers on two RTX 3090s.
exec vllm serve "AskVenice/venice-uncensored" \
  --cpu-offload-gb 6 \
  --dtype bfloat16 \
  --enforce-eager \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32000 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --disable-log-stats
