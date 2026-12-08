
#!/usr/bin/env bash
set -euo pipefail

# Qwen4 35B-A3B - official FP8 checkpoint
# Hardware: 2x RTX 3090 24GB, 126GB RAM
# Tensor parallelism: 2
# CPU weight offload: 8 GiB per GPU
# Context: automatic maximum
# Speculative decoding: native MTP

# Disable telemetry on host.
export HF_HUB_DISABLE_TELEMETRY=1
export HF_XET_TELEMETRY_ENABLED=0
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1

PORT="${PORT:-8000}"
CTX="${CTX:-auto}"
UTIL="${UTIL:-0.94}"
SEQS="${SEQS:-2}"
CHUNK="${CHUNK:-4096}"
MTP="${MTP:-1}"
GPUS="${GPUS:-0,1}"
KV="${KV:-fp8}"
CPU_OFFLOAD="${CPU_OFFLOAD:-4}"
P2P="${P2P:-0}"

MODEL="Qwen/Qwen4-35B-A3B-FP8"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-FP8}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"

# Download and verify model files.
hf download "$MODEL" --local-dir "$MODEL_DIR"

# Speculative decoding.
SPEC_ARGS=()

if [[ "$MTP" != "0" ]]; then
    SPEC_ARGS=(
        --speculative-config
        "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP},\"index_share_for_mtp_iteration\":true}"
    )
fi

# NCCL configuration.
if [[ "$P2P" == "1" ]]; then
    NCCL_ARGS=(-e NCCL_P2P_LEVEL=NVL)
else
    NCCL_ARGS=(
        -e NCCL_P2P_DISABLE=1
        -e NCCL_CUMEM_ENABLE=0
    )
fi

exec docker run -d --restart unless-stopped \
    --name qwen4-fp8 \
    --gpus "\"device=$GPUS\"" \
    --ipc=host \
    -p "0.0.0.0:${PORT}:8000" \
    -v "$MODEL_DIR:/models/model:ro" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -e HF_HUB_DISABLE_TELEMETRY=1 \
    -e HF_XET_TELEMETRY_ENABLED=0 \
    -e VLLM_NO_USAGE_STATS=1 \
    -e DO_NOT_TRACK=1 \
    -e HF_HUB_OFFLINE=1 \
    -e TRANSFORMERS_OFFLINE=1 \
    -e VLLM_USE_RUST_FRONTEND=1 \
    "${NCCL_ARGS[@]}" \
    "$IMAGE" \
    /models/model \
    --served-model-name qwen4-35b-a3b-fp8 \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --disable-custom-all-reduce \
    --host 0.0.0.0 \
    --port 8000 \
    --gpu-memory-utilization "$UTIL" \
    --max-model-len "$CTX" \
    --max-num-seqs "$SEQS" \
    --max-num-batched-tokens "$CHUNK" \
    --cpu-offload-gb "$CPU_OFFLOAD" \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --kv-cache-dtype "$KV" \
    --engram-config.disk_offload false \
    --disable-flashinfer-autotune \
    --language-model-only \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --default-chat-template-kwargs '{"reasoning_effort":"none","preserve_thinking":false}' \
    "${SPEC_ARGS[@]}" \
    "$@"
