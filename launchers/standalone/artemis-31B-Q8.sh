#!/usr/bin/env bash
set -euo pipefail

LLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$LLM_ROOT/llama.cpp/build/bin/llama-server}"
CTX="${CTX:-98304}"
PORT="${PORT:-8000}"

# Text-only Artemis Q8_0 on two GPUs. A recent CUDA-enabled llama.cpp
# build with Gemma 4 support is required; vLLM activation is not needed.
# Override the executable if installed elsewhere:
# LLAMA_SERVER=/absolute/path/to/llama-server ./artemis-31B-Q8-32K.sh
if [[ ! -x "$LLAMA_SERVER" ]]; then
    if command -v llama-server >/dev/null 2>&1; then
        LLAMA_SERVER="$(command -v llama-server)"
    else
        printf 'Missing llama-server: %s\nInstall a recent CUDA-enabled llama.cpp build with Gemma 4 support, or set LLAMA_SERVER.\n' "$LLAMA_SERVER" >&2
        exit 1
    fi
fi

# Do not collide with Venice or another service. This never stops a server.
python3 - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError as exc:
        sys.exit(f"Cannot use port {port}: {exc}. Stop the other server manually before launching Artemis.")
PY

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export GGML_CUDA_P2P=1
export LLAMA_CACHE="$LLM_ROOT/llama-cache"
mkdir -p "$LLAMA_CACHE"

# First actual launch downloads the Q8_0 GGUF into LLAMA_CACHE.
# Tensor split uses both GPUs; all model layers are requested on GPU.
# Runtime VRAM fit and throughput still require a real launch test.
exec "$LLAMA_SERVER" \
  --hf-repo bartowski/TheDrummer_Artemis-31B-v1.2-GGUF \
  --hf-file TheDrummer_Artemis-31B-v1.2-Q8_0.gguf \
  --alias artemis-31b-q8 \
  --host 0.0.0.0 \
  --port "$PORT" \
  --ctx-size "$CTX" \
  --parallel 3 \
  --kv-unified \
  --n-gpu-layers 99 \
  --split-mode tensor \
  --tensor-split 1,1 \
  --flash-attn on \
  --batch-size 1024 \
  --ubatch-size 256 \
  --cache-ram 65536 \
  --jinja
