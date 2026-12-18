#!/usr/bin/env bash
set -euo pipefail

# Prepare-only launcher: nothing is downloaded until you execute this script.
# Author's GGUF conversion of ReadyArt/Wicked-Stuff-31B-Final.
# Example: CTX=65536 PORT=8000 ./wicked-stuff-31B-Q8.sh
# Stop the existing GPU model manually first; a different port does not free VRAM.
LLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$LLM_ROOT/llama.cpp/build/bin/llama-server}"
CTX="${CTX:-32768}"
PORT="${PORT:-8000}"
HOST="${HOST:-0.0.0.0}"

if [[ ! -x "$LLAMA_SERVER" ]]; then
    printf 'Missing executable llama-server: %s\nSet LLAMA_SERVER to a CUDA build with Gemma 4 support.\n' "$LLAMA_SERVER" >&2
    exit 1
fi
command -v python3 >/dev/null 2>&1 || { printf 'Missing python3 for port preflight.\n' >&2; exit 1; }
if [[ ! "$CTX" =~ ^[0-9]+$ ]] || (( CTX < 1 || CTX > 262144 )); then
    printf 'CTX must be an integer from 1 to 262144.\n' >&2
    exit 1
fi

# Advisory bind check only: never kill or restart another service.
python3 - "$HOST" "$PORT" <<'PY'
import socket
import sys
try:
    port = int(sys.argv[2])
    if not 1 <= port <= 65535:
        raise ValueError('port outside 1..65535')
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((sys.argv[1], port))
except (ValueError, OSError) as exc:
    sys.exit(f'Cannot use requested host/port: {exc}. Existing services were not stopped.')
PY

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export GGML_CUDA_P2P=1
export LLAMA_CACHE="${LLAMA_CACHE:-$LLM_ROOT/llama-cache}"
mkdir -p "$LLAMA_CACHE"

# First real launch downloads the author's Q8_0_hb16 artifact into LLAMA_CACHE.
# 32K is an initial capacity target, not a verified fit. No vision projector.
# API listens on the LAN by default, without authentication: trusted network only.
exec "$LLAMA_SERVER" \
    --hf-repo ReadyArt/Wicked-Stuff-31B-Final-GGUF \
    --hf-file Wicked-Stuff-31B-Final-Q8_0_hb16.gguf \
    --alias wicked-stuff-31b-q8 \
    --host "$HOST" \
    --port "$PORT" \
    --ctx-size "$CTX" \
    --parallel 3 \
    --kv-unified \
    --n-gpu-layers 99 \
    --split-mode tensor \
    --tensor-split 1,1 \
    --cache-type-k f16 \
    --cache-type-v f16 \
    --flash-attn on \
    --batch-size 512 \
    --ubatch-size 128 \
    --jinja
