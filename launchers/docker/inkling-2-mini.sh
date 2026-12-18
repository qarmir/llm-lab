#!/usr/bin/env bash
set -euo pipefail

# Prepare local assets on the host before serving.
NAME="${NAME:-inkling-mini}"
BIND="${BIND:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX="${CTX:-500000}"
SEQS="${SEQS:-3}"
CHUNK="${CHUNK:-1024}"
GPUS="${GPUS:-0,1}"
LAB_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
MODEL_DIR="${MODEL_DIR:-$LAB_ROOT/models/Inkling-2-Mini-W4A16}"
REPO_DIR="${REPO_DIR:-$LAB_ROOT/vendor/inkling-vllm-3090}"
OVERLAY_REF=268d5778d9141cd6c0801d0ded58bcc63d1dae63
OVERLAY_URL=https://github.com/tonyd2wild/Inkling-2-Mini-W4A16-RTX3090.git
MODEL_REPO=Tech2wild/Inkling-2-Mini-W4A16
MODEL_REF=88dbe19ae2f9db291c78ba29db9476f7274de7ac
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e}"
die() { printf '[inkling] %s\n' "$*" >&2; exit 1; }
mode=${1:-launch}
[[ $# -le 1 ]] || die 'Expected at most one argument.'
case "$mode" in
  --help|-h)
    printf '%s\n' 'Usage: inkling-2-mini.sh [--build | --prepare]' \
      '  --build     Pull the pinned vLLM image if missing.' \
      '  --prepare   Fetch and verify pinned weights, overlay and image on the host.' \
      '  no args     Start from local assets without downloads or builds.'
    exit 0 ;;
  --build)
    docker image inspect "$IMAGE" >/dev/null 2>&1 || docker pull "$IMAGE"
    exit 0 ;;
  launch|--prepare) ;;
  *) die 'Unknown argument. See --help.' ;;
esac

check_weights() {
python3 - "$MODEL_DIR" "$1" <<'PY'
import hashlib, pathlib, sys

root = pathlib.Path(sys.argv[1])
sizes = {
    'chat_template.jinja': 6868, 'config.json': 3542, 'generation_config.json': 98,
    'hf_quant_config.json': 70165, 'model.safetensors.index.json': 101675,
    'processor_config.json': 461, 'special_tokens_map.json': 529,
    'tokenizer_config.json': 13235,
}
blobs = {
    'model-00001-of-00004.safetensors': (5256955920, '28f4da2604189e50bb691c551f18c64fffa4b5b814968124e4566cd8d268d391'),
    'model-00002-of-00004.safetensors': (5255336992, 'ee72baa674e68ecae7f4b18b77e61f1985d48961d497bd093bc31eb58cfcd565'),
    'model-00003-of-00004.safetensors': (5255337016, 'f257fa02a691c02c079144d22e4bf6c20a94a1de7d0a6f5078e5f7a723d3cce2'),
    'model-00004-of-00004.safetensors': (700711704, 'b15bef190e5eda7e2f8ed71eda81886ef9d2b09bfdd335e07680ab9855db1f22'),
    'mtp.safetensors': (635801416, '7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2'),
    'tiktoken/tokenizer.model': (3386494, 'f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8'),
    'tokenizer.json': (26178678, '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'),
}
sizes.update({name: size for name, (size, _) in blobs.items()})
for name, size in sizes.items():
    path = root / name
    if not path.is_file() or path.stat().st_size != size:
        raise SystemExit(f'Missing file or incorrect size: {path} (expected {size} bytes)')
if sys.argv[2] == 'sha256':
    for name, (_, expected) in blobs.items():
        with (root / name).open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit(f'SHA-256 mismatch: {root / name}; replace the corrupt file and retry --prepare')
PY
}

if [[ "$mode" == --prepare ]]; then
  if [[ ! -e "$REPO_DIR" ]]; then
    mkdir -p -- "$(dirname -- "$REPO_DIR")"
    git clone --no-checkout "$OVERLAY_URL" "$REPO_DIR"
    git -C "$REPO_DIR" checkout --detach "$OVERLAY_REF"
  fi
else
  [[ -d "$REPO_DIR" && -d "$MODEL_DIR" ]] || die 'Local assets are missing; run --prepare on the host.'
fi
[[ $(git -C "$REPO_DIR" rev-parse HEAD) == "$OVERLAY_REF" ]] || die "Expected overlay revision $OVERLAY_REF in $REPO_DIR."
[[ -z $(git -C "$REPO_DIR" status --porcelain -- overlay) ]] || die 'Overlay has local changes.'
if [[ "$mode" == --prepare ]]; then
  if ! check_weights size; then
    command -v hf >/dev/null || die 'Install the Hugging Face hf CLI before preparing weights.'
    mkdir -p -- "$MODEL_DIR"
    available=$(df -B1 --output=avail -- "$MODEL_DIR" | awk 'NR == 2 {print $1}')
    # Budget one full download plus 1 GiB when repairing an incomplete snapshot.
    (( available >= 18207677578 )) || die 'Need at least 17 GiB free on the weights filesystem.'
    HF_HUB_OFFLINE=0 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 hf download "$MODEL_REPO" \
      --revision "$MODEL_REF" --local-dir "$MODEL_DIR" --max-workers 2
  fi
  check_weights sha256
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then docker pull "$IMAGE"; fi
else
  check_weights size || die 'Run --prepare on the host.'
fi
MODEL_DIR=$(realpath -e -- "$MODEL_DIR")
REPO_DIR=$(realpath -e -- "$REPO_DIR")
docker image inspect "$IMAGE" >/dev/null || die 'Missing local image. Run --build on the host.'
labels=()
if [[ -n "${LLM_MANAGER_OWNER:-}" ]]; then labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER"); fi
base=/usr/local/lib/python3.14/dist-packages/vllm/models/inkling2
mounts=()
for mapping in \
  port/ops_init.py:nvidia/ops/__init__.py port/vision.py:nvidia/vision.py \
  port/linear.py:nvidia/ops/linear.py port/conv_mix.py:nvidia/ops/conv_mix.py \
  port/moe_sm90.py:nvidia/ops/moe_sm90.py w4a16/quant_config.py:quant_config.py \
  w4a16/model.py:nvidia/model.py w4a16/moe.py:nvidia/moe.py; do
  src="$REPO_DIR/overlay/${mapping%:*}"
  [[ -s "$src" ]] || die "Missing overlay file: $src"
  mounts+=(-v "$src:$base/${mapping#*:}:ro")
done
if [[ "$mode" == --prepare ]]; then
  printf '[inkling] Verified weights and overlay. Local image ready: %s\n' "$IMAGE"
  exit 0
fi
exec docker run --detach --init --pull=never --name "$NAME" "${labels[@]}" \
  --gpus "\"device=$GPUS\"" --ipc=host -p "$BIND:$PORT:8000" \
  -e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PHB}" -e HF_HUB_OFFLINE=1 \
  -v "$MODEL_DIR:/models/model:ro" "${mounts[@]}" "$IMAGE" /models/model \
  --served-model-name inkling-2-mini-w4a16 inkling-2-mini \
  --host 0.0.0.0 --port 8000 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --tensor-parallel-size 2 --disable-custom-all-reduce --language-model-only \
  --max-model-len "$CTX" --max-num-batched-tokens "$CHUNK" --max-num-seqs "$SEQS" \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
  --default-chat-template-kwargs '{"reasoning_effort":"none"}'
