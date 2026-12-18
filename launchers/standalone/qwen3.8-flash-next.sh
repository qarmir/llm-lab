
#!/usr/bin/env bash
set -euo pipefail

LLM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-$LLM_ROOT/llama.cpp/build/bin/llama-server}"
CTX="${CTX:-262144}"
PORT="${PORT:-8000}"

# Total GPU expert cache across two RTX 3090 cards.
# Start conservatively; tune after verifying memory usage.
MOE_CACHE_MIB="${MOE_CACHE_MIB:-32768}"
MOE_CPU_SHARE="${MOE_CPU_SHARE:-0}"
# The expert cache requires layer mode. Tensor mode is available without it.
split_mode=layer
if [[ "$MOE_CACHE_MIB" == 0 ]]; then
    split_mode=tensor
fi

if [[ ! -x "$LLAMA_SERVER" ]]; then
    if command -v llama-server >/dev/null 2>&1; then
        LLAMA_SERVER="$(command -v llama-server)"
    else
        printf 'Missing llama-server: %s\n' "$LLAMA_SERVER" >&2
        exit 1
    fi
fi

# Check that the requested port is available.
python3 - "$PORT" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("0.0.0.0", port))
    except OSError as exc:
        sys.exit(f"Cannot use port {port}: {exc}")
PY

# Expose both GPUs to llama.cpp.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,0}"
export GGML_CUDA_P2P=1

# Hugging Face model cache.
export LLAMA_CACHE="$LLM_ROOT/llama-cache"
mkdir -p "$LLAMA_CACHE"

# The first launch downloads both IQ3_S GGUF shards.
# MoE expert weights live in host RAM, with an
# actively managed expert cache distributed over both GPUs by default.

exec "$LLAMA_SERVER" \
  --hf-repo ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF \
  --hf-file IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --no-mmproj \
  --alias qwen3.8-flash-next \
  --host 0.0.0.0 \
  --port "$PORT" \
  --ctx-size "$CTX" \
  --parallel 3 \
  --kv-unified \
  --n-gpu-layers 99 \
  --split-mode "$split_mode" \
  --tensor-split 1,1 \
  --cpu-moe \
  --moe-cache-mib "$MOE_CACHE_MIB" \
  --moe-cache-cpu-share "$MOE_CPU_SHARE" \
  --load-mode none \
  --flash-attn on \
  --batch-size 16536 \
  --ubatch-size 256 \
  --cache-ram 65536 \
  --jinja
