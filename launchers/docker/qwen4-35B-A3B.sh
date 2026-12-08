
#!/usr/bin/env bash
set -euo pipefail

# Qwen4 35B-A3B W4A16 + FP8 PLE
# Hardware: 2x RTX 3090 24GB, Ampere
# Engine: vLLM Qwen4 day-0 Docker image
# Context: automatic maximum
# Speculative decoding: native MTP

PORT="${PORT:-8000}"
CTX="${CTX:-auto}"
UTIL="${UTIL:-0.94}"
SEQS="${SEQS:-1}"
CHUNK="${CHUNK:-8192}"
MTP="${MTP:-1}"
GPUS="${GPUS:-0,1}"
KV="${KV:-fp8}"
DISK_OFFLOAD="${DISK_OFFLOAD:-false}"
P2P="${P2P:-0}"

MODEL="Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen4-35B-A3B-W4A16-FP8PLE}"
IMAGE="${IMAGE:-vllm/vllm-openai:qwen4}"

# Download model if necessary.
if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]]; then
    hf download "$MODEL" --local-dir "$MODEL_DIR"
fi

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
    --name qwen4-mtp \
    --gpus "\"device=$GPUS\"" \
    --ipc=host \
    -p "0.0.0.0:${PORT}:8000" \
    -v "$MODEL_DIR:/models/model:ro" \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -e VLLM_USE_RUST_FRONTEND=1 \
    "${NCCL_ARGS[@]}" \
    "$IMAGE" \
    /models/model \
    --served-model-name qwen4-35b-a3b \
    --trust-remote-code \
    --tensor-parallel-size 2 \
    --disable-custom-all-reduce \
    --host 0.0.0.0 \
    --port 8000 \
    --gpu-memory-utilization "$UTIL" \
    --max-model-len "$CTX" \
    --max-num-seqs "$SEQS" \
    --max-num-batched-tokens "$CHUNK" \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --kv-cache-dtype "$KV" \
    --engram-config.disk_offload "$DISK_OFFLOAD" \
    --language-model-only \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --default-chat-template-kwargs '{"reasoning_effort":"off","preserve_thinking":false}' \
    "${SPEC_ARGS[@]}" \
    "$@"
