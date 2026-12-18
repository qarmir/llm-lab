#!/usr/bin/env bash
set -euo pipefail
# Run on the GPU VM. Requires Docker, NVIDIA Container Toolkit, git, hf CLI.
LAB_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
ROOT="${ROOT:-$LAB_ROOT/models/qwen4-strata}"
REPO="${REPO:-$LAB_ROOT/vendor/Strata-sm86}"
REF=ab483d06eab83801b239c427a473a5d9dbd02dab
QUANT="${QUANT:-IQ3_S}"
CTX="${CTX:-655360}"
GPUS="${GPUS:-0,1}"
KV="${KV:-int8}"
CHUNK="${CHUNK:-4096}"
DRAFT="${DRAFT:-dflash2}"
PORT="${PORT:-8000}"
BIND="${BIND:-0.0.0.0}"
NAME="${NAME:-qwen4-strata}"
JOBS="${JOBS:-8}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}"
export HF_HUB_DISABLE_TELEMETRY=1 HF_XET_TELEMETRY_ENABLED=0 DO_NOT_TRACK=1
usage() { printf '%s\n' 'Usage: qwen4-strata.sh [--build | --prepare]'; }
mode=${1:-launch}
case "$mode" in
  -h|--help) usage; exit 0 ;;
  launch|--build|--prepare) ;;
  *) usage >&2; exit 1 ;;
esac
COMMIT="$REF"
IMAGE="strata-sm86:${COMMIT:0:12}"
RUNTIME="$ROOT/runtime/$COMMIT/$QUANT"
NG='ngram/Qwen4-35B-A3B-ngram-BF16.gguf'

build_image() {
  local cloned=0 repo_status repo_head
  if [[ ! -d "$REPO/.git" ]]; then
    mkdir -p -- "$(dirname -- "$REPO")"
    git clone https://github.com/alesha-pro/Strata.git "$REPO"
    cloned=1
  fi
  repo_status=$(git -C "$REPO" status --porcelain)
  [[ -z $repo_status ]] || {
    echo "Expected a clean Strata checkout at $COMMIT" >&2; exit 1;
  }
  repo_head=$(git -C "$REPO" rev-parse HEAD)
  if (( cloned )) || [[ $repo_head != "$COMMIT" ]]; then
    if ! git -C "$REPO" cat-file -e "${COMMIT}^{commit}" 2>/dev/null; then
      git -C "$REPO" fetch origin main
    fi
    git -C "$REPO" checkout --detach "$COMMIT"
    repo_head=$(git -C "$REPO" rev-parse HEAD)
    repo_status=$(git -C "$REPO" status --porcelain)
  fi
  [[ $repo_head == "$COMMIT" && -z $repo_status ]] || {
    echo "Expected a clean Strata checkout at $COMMIT" >&2; exit 1;
  }
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build --build-arg CUDA_IMAGE="$CUDA_IMAGE" --build-arg JOBS="$JOBS" -t "$IMAGE" -f - "$REPO" <<'DOCKER'
ARG CUDA_IMAGE
FROM ${CUDA_IMAGE}
ARG JOBS=8
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build python3 python3-venv git ca-certificates curl libcurl4-openssl-dev libssl-dev pkg-config && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install numpy regex jinja2 requests huggingface_hub
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /opt/strata
COPY . .
RUN cmake -S engine -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=64 && cmake --build build --target strata -j "$JOBS"
DOCKER
  fi
}

if [[ "$mode" == --build ]]; then
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    build_image
  fi
  exit 0
fi

case "$QUANT" in IQ3_S|IQ3_XXS) ;; *) echo 'Unsupported QUANT' >&2; exit 1;; esac
case "$DRAFT" in dflash2|off) ;; *) echo 'DRAFT must be dflash2 or off' >&2; exit 1;; esac
[[ "$CTX" =~ ^[0-9]+$ ]] && (( CTX > 0 && CTX <= 1048576 )) || exit 1

if [[ "$mode" == --prepare ]]; then
mkdir -p "$ROOT"
ROOT=$(realpath -e -- "$ROOT")
RUNTIME="$ROOT/runtime/$COMMIT/$QUANT"
build_image
BASE="Qwen4-35B-A3B-GSQ-RCO-${QUANT}"
MODEL_REPO='ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF'
MODEL_REV=5ad37d0645bfce69cab202c1077fad1243e25bed
hf download "$MODEL_REPO" "$BASE-00001-of-00002.gguf" "$NG" --revision "$MODEL_REV" --local-dir "$ROOT"
if [[ "$DRAFT" == dflash2 && ! -s "$ROOT/dflash2-q4_0-sel4.pack" ]]; then
  hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF dflash2-q4_0-sel4.pack --local-dir "$ROOT"
fi
# Only the draft pack is taken from the fork author's model repository; no control vector.
# Use the original BF16 PLE and original GSQ-RCO weights.
mkdir -p "$RUNTIME"
if [[ ! -f "$RUNTIME/.prepared" ]]; then
  docker run --rm --network none -v "$ROOT:/models" "$IMAGE" bash -euc '
    base=$1; out=$2
    python terminal/tools/qwen4_split_gguf.py --gguf "/models/$base-00001-of-00002.gguf" --out "$out/trunk.gguf"
    python terminal/tools/iq_pack.py --gguf "$out/trunk.gguf" --out "$out/pack" --compat-bf16
  ' bash "$BASE" "/models/runtime/$COMMIT/$QUANT"
  # The profile is the uniform 40x256 ranking published by the fork author.
  [[ -s "$ROOT/expert-profile-40x256.bin" ]] || hf download alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF expert-profile-40x256.bin --local-dir "$ROOT"
  touch "$RUNTIME/.prepared"
fi
# Prepare tokenizer independently from the weight pack.
if [[ ! -s "$RUNTIME/tokenizer/vocab.json" ]]; then
  echo "Preparing tokenizer..."

  docker run --rm --network none \
    -v "$ROOT:/models" \
    "$IMAGE" bash -euc '
      tool=$(find /opt/strata -name strata_tokenizer.py -type f -print -quit)

      if [[ -z "$tool" ]]; then
        echo "Tokenizer extraction tool not found" >&2
        exit 1
      fi

      python "$tool" \
        --gguf "$1/trunk.gguf" \
        --out "$1"

      test -s "$1/tokenizer/vocab.json"
    ' bash "/models/runtime/$COMMIT/$QUANT"
fi
exit 0
fi

ROOT=$(realpath -e -- "$ROOT")
docker image inspect "$IMAGE" >/dev/null || { echo 'Missing engine image. Run --build first.' >&2; exit 1; }
for file in "runtime/$COMMIT/$QUANT/"{trunk.gguf,pack/index.txt,pack/dense.bin,tokenizer/vocab.json} "$NG" expert-profile-40x256.bin; do
  [[ -s "$ROOT/$file" ]] || { echo "Missing $ROOT/$file; run --prepare first." >&2; exit 1; }
done
if [[ "$DRAFT" == dflash2 ]]; then
  [[ -s "$ROOT/dflash2-q4_0-sel4.pack" ]] || { echo 'Missing draft pack; run --prepare first.' >&2; exit 1; }
fi
config=$(python3 - "$COMMIT" "$QUANT" "$CTX" "$GPUS" "$KV" "$CHUNK" "$DRAFT" <<'PY'
import json,sys
from pathlib import Path
commit,quant,ctx,gpus,kv,chunk,draft=sys.argv[1:]
p=Path('/models/runtime')/commit/quant
args=['--pack',str(p/'pack'),'--native',str(p/'trunk.gguf'),'--native-dense-gguf',str(p/'trunk.gguf'),'--ple-gguf','/models/ngram/Qwen4-35B-A3B-ngram-BF16.gguf','--expert-profile','/models/expert-profile-40x256.bin','--expert-cache','auto','--prefill',chunk,'--max-context',ctx,'--kv',kv,'--vram-reserve-mib','1024','--spec','2']
if draft=='dflash2':
    args += ['--draft','dflash2','--draft-model','/models/dflash2-q4_0-sel4.pack','--draft-fallback','none']
cfg={'exe':'/opt/strata/build/strata','cwd':'/opt/strata','model_name':'Qwen4-35B-A3B-GSQ-RCO-'+quant,'geometry':'q4_lite','backend':'cuda','tokenizer':str(p/'tokenizer'),'args':args,'gpu':list(range(len(gpus.split(',')))),'layer_split':'auto','parallel':3,'drafting':draft,'open_browser':False,'allowed_hosts':['llm-server.lan','localhost','127.0.0.1'],'env':{'STRATA_NO_ARENA_THP':'1','STRATA_GDN_SPLIT':'16','STRATA_MOE_SH9':'0'}}
cfg.update({'reasoning_close_retry': True})
print(json.dumps(cfg))
PY
)
labels=()
if [[ -n "${LLM_MANAGER_OWNER:-}" ]]; then labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER"); fi
exec docker run --detach --init --pull=never \
  --name "$NAME" "${labels[@]}" \
  -p "$BIND:$PORT:8000" \
  --gpus "\"device=$GPUS\"" --ipc=host \
  -v "$ROOT:/models:ro" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e HF_HUB_OFFLINE=1 \
  -e HF_HUB_DISABLE_TELEMETRY=1 -e DO_NOT_TRACK=1 \
  -e "STRATA_LAUNCH_CONFIG=$config" \
  "$IMAGE" /bin/sh -ec '
    printf "%s\n" "$STRATA_LAUNCH_CONFIG" > /tmp/strata-launch.json
    unset STRATA_LAUNCH_CONFIG
    exec "$@"
  ' strata-launch python terminal/serve/server.py \
  --engine strata --config /tmp/strata-launch.json --host 0.0.0.0 --port 8000
