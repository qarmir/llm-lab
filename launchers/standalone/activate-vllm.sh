#!/usr/bin/env bash
#source ${VLLM_ROOT}/vllm-venv/bin/activate
#export HF_HOME=${VLLM_ROOT}/huggingface
#export VLLM_CACHE_ROOT=${VLLM_ROOT}/vllm-cache

# CUDA toolkit/NVCC installed inside the vLLM virtualenv via NVIDIA Python packages.
# FlashInfer JIT needs nvcc and CUDA_HOME; this machine does not have /usr/local/cuda.
#export CUDA_HOME=${VLLM_ROOT}/vllm-venv/lib/python3.12/site-packages/nvidia/cu13
#export PATH="$CUDA_HOME/bin:$PATH"
#export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"

# NVIDIA CUDA pip packages use lib/ and versioned libcudart.so.13, while
# FlashInfer's generated ninja file links against $CUDA_HOME/lib64 -lcudart.
#ln -sfn lib "$CUDA_HOME/lib64"
#ln -sfn libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"

#mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"
#echo "vLLM environment activated: $(python --version), vLLM $(vllm --version 2>/dev/null || true), nvcc $(nvcc --version 2>/dev/null | grep -o 'release [^,]*' | head -1 || echo unavailable)"



VLLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

source "$VLLM_ROOT/vllm-venv314/bin/activate"

export HF_HOME="$VLLM_ROOT/huggingface"
export VLLM_CACHE_ROOT="$VLLM_ROOT/vllm-cache"
# Allow direct NCCL transfers across this host's PCIe host bridge.
export NCCL_P2P_LEVEL="${NCCL_P2P_LEVEL:-PHB}"

# CUDA Toolkit installed through pip
export CUDA_HOME="$VIRTUAL_ENV/lib/python3.14/site-packages/nvidia/cu13"

if [[ -d "$CUDA_HOME/bin" ]]; then
    export PATH="$CUDA_HOME/bin:$PATH"
fi

if [[ -d "$CUDA_HOME/lib" ]]; then
    export LD_LIBRARY_PATH="$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
fi

mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT"

echo "Python: $(python --version)"
echo "vLLM: $(vllm --version)"
echo "CUDA: $(nvcc --version 2>/dev/null | grep -o 'release [^,]*' | head -1)"
