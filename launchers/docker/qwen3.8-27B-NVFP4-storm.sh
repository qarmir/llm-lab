#!/usr/bin/env bash
set -euo pipefail

# Exact model, image and serving arguments from:
# https://enterprise.stormbpmn.com/en/ai/self-hosted-llm/deploy-vllm.html#docker-compose-yml
# --build pulls the reference image; normal launch applies the patch and starts vLLM.
# NVFP4 hardware/runtime compatibility must be checked before use (RTX 3090
# does not provide native NVFP4). No automatic FP8/model substitution is made.
# API listens on all host IPv4 interfaces; nginx is not started.
# No API authentication: restrict access to trusted LAN clients with a firewall.
# Optional: export HF_TOKEN in the calling shell; never put it in this file.

LLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
IMAGE=vllm/vllm-openai:v0.27.1
usage() { printf '%s\n' 'Usage: qwen3.8-27B-NVFP4-storm.sh [--build]'; }
case "${1:-}" in
    --help|-h) usage; exit 0 ;;
    --build)
        docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"
        exit 0 ;;
    '') ;;
    *) usage >&2; exit 1 ;;
esac

for tool in docker curl python3; do
    command -v "$tool" >/dev/null 2>&1 || { printf 'Missing dependency: %s\n' "$tool" >&2; exit 1; }
done
docker info >/dev/null

# Advisory port preflight; never stop an existing service.
python3 - <<'PY'
import socket
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(('0.0.0.0', 8000))
    except OSError:
        raise SystemExit('Port 8000 is occupied. Existing services were not stopped.')
PY

printf '%s\n' 'Using the reference NVFP4 configuration unchanged; RTX 3090 compatibility is NOT established.' >&2
WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT
# Same PR and exclusion of tests as the reference gh pr diff command.
curl --fail --location --silent --show-error \
    https://github.com/vllm-project/vllm/pull/48375.diff -o "$WORK/full.patch"
python3 - "$WORK/full.patch" "$WORK/pr-48375.patch" <<'PY'
import pathlib
import sys
keep = False
result = []
for line in pathlib.Path(sys.argv[1]).read_text().splitlines(keepends=True):
    if line.startswith('diff --git '):
        keep = 'tests/' not in line
    if keep:
        result.append(line)
if not result:
    raise SystemExit('PR 48375 contains no production patch; refusing to launch.')
pathlib.Path(sys.argv[2]).write_text(''.join(result))
PY
mkdir -p "$LLM_ROOT/huggingface"

# Foreground container: Ctrl-C stops it. No restart policy or service installation.
# sh applies the reference patch fail-closed, then execs vLLM with unchanged args.
docker run --rm --name qwen3.8-27b-storm \
    --gpus all --shm-size 16gb \
    -e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PHB}" -e HF_HUB_ENABLE_HF_TRANSFER=1 -e HF_TOKEN \
    -v "$LLM_ROOT/huggingface:/root/.cache/huggingface" \
    -v "$WORK/pr-48375.patch:/tmp/pr-48375.patch:ro" \
    -p 0.0.0.0:8000:8000 \
    --entrypoint /bin/sh \
    "$IMAGE" -c '
set -eu
TARGET=/usr/local/lib/python3.12/dist-packages
FILE=$TARGET/vllm/v1/core/single_type_kv_cache_manager.py
if grep -q "max_num_blocks -= 1" "$FILE"; then
    printf "%s\n" "[pr-48375] already applied"
elif patch -p1 -d "$TARGET" --fuzz=3 --forward < /tmp/pr-48375.patch && grep -q "max_num_blocks -= 1" "$FILE"; then
    printf "%s\n" "[pr-48375] applied"
else
    printf "%s\n" "[pr-48375] patch failed; refusing to start" >&2
    exit 1
fi
exec vllm serve "$@"
' storm-vllm \
    unsloth/Qwen3.8-27B-NVFP4 \
    --served-model-name qwen3.8-27b \
    --tensor-parallel-size 2 \
    --linear-backend marlin \
    --trust-remote-code \
    --max-model-len 262144 \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.85 \
    --max-num-seqs 16 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser qwen3 \
    --default-chat-template-kwargs '{"enable_thinking": false, "preserve_thinking": true}' \
    --override-generation-config '{"temperature":0.7,"top_p":0.8,"top_k":20,"repetition_penalty":1.0}' \
    --host 0.0.0.0 \
    --port 8000
