#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"
vllm serve google/gemma-4-E4B-it --tensor-parallel-size 2 --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.96 --enforce-eager --disable-log-stats --max-model-len 128000
#vllm serve google/gemma-4-26B-A4B-it --tensor-parallel-size 2 --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.50 --enforce-eager --disable-log-stats --max-model-len 128000 --quantization gguf
