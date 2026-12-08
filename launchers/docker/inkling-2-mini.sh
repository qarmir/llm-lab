
#!/usr/bin/env bash
set -euo pipefail

# Inkling 2 Mini W4A16 - 2x RTX 3090
# vLLM Ampere port, DSpark speculative decoding
#
# Requirements:
#   Docker + NVIDIA Container Toolkit
#   git, hf (huggingface_hub CLI)
#
# Model: Tech2wild/Inkling-2-Mini-W4A16
# Context: 240000 tokens
# Endpoint: http://0.0.0.0:8000/v1

PORT="${PORT:-8000}"
CTX="${CTX:-500000}"
SEQS="${SEQS:-3}"
CHUNK="${CHUNK:-1024}"
GPUS="${GPUS:-0,1}"

MODEL_DIR="${MODEL_DIR:-$HOME/models/Inkling-2-Mini-W4A16}"
REPO_DIR="${REPO_DIR:-$HOME/inkling-vllm-3090}"

# Pin the tested image, because the overlay depends
# on the exact vLLM version inside this image.
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e}"

for cmd in docker git hf nvidia-smi; do
    command -v "$cmd" >/dev/null 2>&1 || {
        echo "Missing dependency: $cmd" >&2
        exit 1
    }
done

# Download model once.
if [[ ! -f "$MODEL_DIR/model.safetensors.index.json" ]] || \
   [[ ! -f "$MODEL_DIR/mtp.safetensors" ]]; then
    mkdir -p "$MODEL_DIR"
    hf download Tech2wild/Inkling-2-Mini-W4A16 \
        --local-dir "$MODEL_DIR"
fi

# Install the RTX 3090 vLLM compatibility overlay.
if [[ ! -f "$REPO_DIR/launch_tp2_max.sh" ]]; then
    git clone \
        https://github.com/tonyd2wild/Inkling-2-Mini-W4A16-RTX3090 \
        "$REPO_DIR"
fi

# Launch vLLM using the tested Ampere overlay.
PORT="$PORT" \
MAXLEN="$CTX" \
SEQS="$SEQS" \
CHUNK="$CHUNK" \
GPUS="$GPUS" \
MODEL_DIR="$MODEL_DIR" \
IMAGE="$IMAGE" \
NAME="inkling-mini" \
bash "$REPO_DIR/launch_tp2_max.sh" \
    --default-chat-template-kwargs '{"reasoning_effort":"none"}'

echo "Container: inkling-mini"
echo "Endpoint: http://localhost:$PORT/v1"
echo "Logs: docker logs -f inkling-mini"
