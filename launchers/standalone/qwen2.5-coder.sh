#!/bin/bash

source "$(dirname -- "${BASH_SOURCE[0]}")/activate-vllm.sh"
vllm serve Qwen/Qwen2.5-Coder-32B-Instruct-GPTQ-Int8 --tensor-parallel-size 2 --host 0.0.0.0 --port 8000 --gpu-memory-utilization 0.96 --enforce-eager --disable-log-stats --max-model-len 32000
