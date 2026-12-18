#!/bin/bash
set -euo pipefail

# Qwen3.8 27B fast long-context launch.
# Docs/recipe notes:
# - Qwen3.8-27B native context: 262144 tokens.
# - FP8 checkpoint is intended for vLLM and should be faster/lighter than BF16.
# - vLLM recipe uses --max-model-len 262144 and --kv-cache-dtype fp8.
#
# Local machine:
# - 2x RTX 3090, so tensor parallel is 2 here (recipe TP4 is for larger GPU trays).
# - Thinking is disabled by default for speed/direct answers, matching the old qwen3.6 200K script.

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
IMAGE=vllm/vllm-openai:v0.32.0
usage() { printf '%s\n' 'Usage: qwen3.8-27B-FP8-docker.sh [--build]'; }
case "${1:-}" in
  --help|-h) usage; exit 0 ;;
  --build)
    docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"
    exit 0 ;;
  '') ;;
  *) usage >&2; exit 1 ;;
esac

PORT="${PORT:-8000}"
BIND="${BIND:-0.0.0.0}"
NAME="${NAME:-qwen38-mtp}"
HF_CACHE="${HF_CACHE:-$ROOT/huggingface}"
test -d "$HF_CACHE" || { echo "Missing Hugging Face cache: $HF_CACHE" >&2; exit 1; }
labels=()
if [[ -n "${LLM_MANAGER_OWNER:-}" ]]; then
  labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER")
fi
docker run --detach --init --pull=never \
  --name "$NAME" "${labels[@]}" \
  --gpus all \
  --ipc=host \
  -p "$BIND:$PORT:8000" \
  -e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PHB}" -e HF_HUB_OFFLINE=1 \
  --mount "type=bind,source=$HF_CACHE,target=/root/.cache/huggingface,readonly" \
  "$IMAGE" \
  Qwen/Qwen3.8-27B-FP8 \
  --served-model-name Qwen/Qwen3.8-27B-FP8 \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8000 \
  --gpu-memory-utilization 0.92 \
  --max-model-len 240000 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 8192 \
  --enable-chunked-prefill \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --default-chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":false}' \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
