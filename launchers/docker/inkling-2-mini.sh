#!/usr/bin/env bash
set -euo pipefail

# Local weights and the pinned RTX 3090 overlay must be prepared separately.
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
IMAGE="${IMAGE:-vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e}"
die() { printf '[inkling] %s\n' "$*" >&2; exit 1; }
[[ $(git -C "$REPO_DIR" rev-parse HEAD) == "$OVERLAY_REF" ]] || die "Expected overlay revision $OVERLAY_REF in $REPO_DIR."
[[ -z $(git -C "$REPO_DIR" status --porcelain -- overlay) ]] || die 'Overlay has local changes.'
MODEL_DIR=$(realpath -e -- "$MODEL_DIR")
REPO_DIR=$(realpath -e -- "$REPO_DIR")
python3 - "$MODEL_DIR" <<'PY'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
for name in set(json.loads((root / 'model.safetensors.index.json').read_text())['weight_map'].values()) | {'mtp.safetensors'}:
    if not (root / name).is_file() or not (root / name).stat().st_size:
        raise SystemExit(f'Missing Inkling weights: {root / name}')
PY
docker image inspect "$IMAGE" >/dev/null || die "Prepare local image $IMAGE first."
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
exec docker run --detach --init --pull=never --name "$NAME" "${labels[@]}" \
  --gpus "\"device=$GPUS\"" --ipc=host -p "$BIND:$PORT:8000" \
  -e NCCL_P2P_LEVEL=NVL -e HF_HUB_OFFLINE=1 \
  -v "$MODEL_DIR:/models/model:ro" "${mounts[@]}" "$IMAGE" /models/model \
  --served-model-name inkling-2-mini-w4a16 inkling-2-mini \
  --host 0.0.0.0 --port 8000 \
  --reasoning-parser inkling --enable-auto-tool-choice --tool-call-parser inkling \
  --tensor-parallel-size 2 --disable-custom-all-reduce --language-model-only \
  --max-model-len "$CTX" --max-num-batched-tokens "$CHUNK" --max-num-seqs "$SEQS" \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7}' \
  --default-chat-template-kwargs '{"reasoning_effort":"none"}'
