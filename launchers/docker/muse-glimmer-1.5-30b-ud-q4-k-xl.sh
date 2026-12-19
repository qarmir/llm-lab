#!/usr/bin/env bash
set -euo pipefail

# Muse Glimmer 1.5 30B (unsloth UD-Q4_K_XL) on llama.cpp, 2x RTX 3090 (sm_86).
# Weights: single-file GGUF + mmproj for vision, pinned revision, sha256-verified.
# The vllm venv's hf CLI is broken on this host (stale shebang), so --prepare
# downloads with curl and verifies the publisher's sha256 values instead.
LAB_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
ROOT="${ROOT:-$LAB_ROOT/models/muse-glimmer}"
REPO="${REPO:-$LAB_ROOT/vendor/llama.cpp-muse}"
# llama.cpp at the merge commit of PR #35153 (muse-glimmer 1.5 vision/video in
# mtmd), which the muse-glimmer-1.5 mmproj requires.
REF=b4db4ebf88c515e9d525c4065748741e0912e829
IMAGE="llama-cpp-sm86:${REF:0:12}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:12.8.1-devel-ubuntu24.04}"
JOBS="${JOBS:-16}"

MODEL_REPO=unsloth/Muse-Glimmer-1.5-30B-GGUF
MODEL_REV=2f2d818a542e31d00203291df69713c8fbbf11bf
WEIGHT=Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf
MMPROJ=mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
WEIGHT_SHA256=638bff03d01a73b9a6efb869f8044e629f42664e947d1fc41956cdc192d584fa
MMPROJ_SHA256=117d56155de6e58119cc05d29ec1a7a9870c27430ec519648c3323bd3179a629
DRAFT_GGUF=dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf
DRAFT_SHA256=06617fd223cfaaa9ced6eb06d926a63e28b91f3ddfe9601de39933203f0e4be9
DRAFT_SIZE=1883987232
DRAFT="${DRAFT:-off}"
# The engine must postdate llama.cpp PR #35153 (merged 2026-12-18) to load the
# muse-glimmer-1.5 mmproj; the pinned REF is that merge commit. USE_MMPROJ=off
# serves text-only on engines older than the pin.
USE_MMPROJ="${USE_MMPROJ:-on}"

CTX="${CTX:-600000}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8000}"
BIND="${BIND:-0.0.0.0}"
NAME="${NAME:-lab-muse-glimmer}"
ALIAS="Muse-Glimmer-1.5-30B-UD-Q4_K_XL"

usage() {
  cat <<'EOF'
Usage: muse-glimmer-1.5-30b-ud-q4-k-xl.sh [--build | --prepare | --print-config]
  --build         Build the pinned llama.cpp Docker image for sm_86 (no weights needed).
  --prepare       Download and sha256-verify the pinned GGUF weights into ROOT.
  --print-config  Print the launch configuration without starting Docker.
  no arguments    Start the API in a detached container. Use docker logs -f to follow it.

Weights go to models/muse-glimmer/ (about 17.4 GB); the image needs space on the
Docker storage filesystem. Settings: CTX=600000 GPUS=0,1 PORT=8000 BIND=0.0.0.0
NAME=lab-muse-glimmer JOBS=16 DRAFT=off USE_MMPROJ=on. DRAFT=dflash2 also downloads the
1.9 GB DFlash2 drafter and enables speculative decoding (verify before
making it the default). USE_MMPROJ=off serves text-only. Sampling defaults
follow the model card (temperature 1.0, top_p 0.95, top_k 64).
For local-only launch, set BIND=127.0.0.1.
EOF
}
die() { printf '[muse-glimmer] %s\n' "$*" >&2; exit 1; }

[[ $# -le 1 ]] || die 'Expected at most one option; see --help.'
mode=${1:-launch}
case "$mode" in
  -h|--help) usage; exit 0 ;;
  launch|--build|--prepare|--print-config) ;;
  *) die 'Unknown option; see --help.' ;;
esac

build_image() {
  local cloned=0 repo_status repo_head
  if [[ ! -d "$REPO/.git" ]]; then
    mkdir -p -- "$(dirname -- "$REPO")"
    git clone https://github.com/ggml-org/llama.cpp.git "$REPO"
    cloned=1
  fi
  repo_status=$(git -C "$REPO" status --porcelain)
  [[ -z $repo_status ]] || {
    echo "Expected a clean llama.cpp checkout at $REF" >&2; exit 1;
  }
  repo_head=$(git -C "$REPO" rev-parse HEAD)
  if (( cloned )) || [[ $repo_head != "$REF" ]]; then
    if ! git -C "$REPO" cat-file -e "${REF}^{commit}" 2>/dev/null; then
      git -C "$REPO" fetch origin
    fi
    git -C "$REPO" checkout --detach "$REF"
    repo_head=$(git -C "$REPO" rev-parse HEAD)
    repo_status=$(git -C "$REPO" status --porcelain)
  fi
  [[ $repo_head == "$REF" && -z $repo_status ]] || {
    echo "Expected a clean llama.cpp checkout at $REF" >&2; exit 1;
  }
  if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    docker build --build-arg CUDA_IMAGE="$CUDA_IMAGE" --build-arg JOBS="$JOBS" -t "$IMAGE" -f - "$REPO" <<'DOCKER'
ARG CUDA_IMAGE
FROM ${CUDA_IMAGE}
ARG JOBS=16
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build git ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/llama.cpp
COPY . .
# LLAMA_USE_PREBUILT_UI=OFF: the HF bucket's "latest" UI assets drifted past this
# commit's validator (missing bundle[hash].js/css); the API server needs no web UI.
# libggml-cuda.so records DT_NEEDED libcuda.so.1 (driver API); the container only
# has the stub libcuda.so, so alias it for the linker. The real driver library is
# injected by the NVIDIA container toolkit at runtime.
RUN ln -sf /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/lib64/stubs/libcuda.so.1 && \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DCMAKE_EXE_LINKER_FLAGS="-L/usr/local/cuda/lib64/stubs -Wl,-rpath-link,/usr/local/cuda/lib64/stubs" && cmake --build build --target llama-server -j "$JOBS"
DOCKER
  fi
}

download_verified() {
  local file=$1 expected=$2 want=$3 tmp url
  if [[ -f "$ROOT/$file" ]] && printf '%s  %s\n' "$expected" "$ROOT/$file" | sha256sum -c --status 2>/dev/null; then
    echo "OK $file"
    return 0
  fi
  url="https://huggingface.co/$MODEL_REPO/resolve/$MODEL_REV/$file?download=true"
  tmp="$ROOT/$file.part"
  echo "Downloading $file ($want bytes)"
  curl -fL --retry 3 -C - -o "$tmp" "$url"
  local got
  got=$(stat -c %s "$tmp")
  [[ $got == "$want" ]] || die "$file: size $got != $want"
  printf '%s  %s\n' "$expected" "$tmp" | sha256sum -c --status || die "$file: sha256 mismatch"
  mv "$tmp" "$ROOT/$file"
  echo "OK $file"
}

if [[ "$mode" == --build ]]; then
  build_image
  exit 0
fi

if [[ "$mode" == --prepare ]]; then
  mkdir -p "$ROOT"
  download_verified "$WEIGHT" "$WEIGHT_SHA256" 15686273120
  download_verified "$MMPROJ" "$MMPROJ_SHA256" 1664293824
  if [[ "$DRAFT" == dflash2 ]]; then
    download_verified "$DRAFT_GGUF" "$DRAFT_SHA256" "$DRAFT_SIZE"
  fi
  exit 0
fi

[[ $CTX =~ ^[0-9]+$ ]] && (( CTX > 0 )) || die 'CTX must be a positive integer'
case "$DRAFT" in dflash2|off) ;; *) die 'DRAFT must be dflash2 or off' ;; esac
case "$USE_MMPROJ" in on|off) ;; *) die 'USE_MMPROJ must be on or off' ;; esac

server_args=(
  --model "/models/$WEIGHT"
  --alias "$ALIAS"
  --host 0.0.0.0
  --port 8000
  --ctx-size "$CTX"
  --n-gpu-layers 999
  --temp 1.0
  --top-p 0.95
  --top-k 64
)
if [[ "$USE_MMPROJ" == on ]]; then
  server_args+=(--mmproj "/models/$MMPROJ")
fi
if [[ "$DRAFT" == dflash2 ]]; then
  server_args+=(
    --model-draft "/models/$DRAFT_GGUF"
    --spec-type draft-dflash2
    --spec-draft-n-max 7
    --flash-attn on
  )
fi

if [[ "$mode" == --print-config ]]; then
  vol="$ROOT:/models"
else
  ROOT=$(realpath -e -- "$ROOT")
  vol="$ROOT:/models:ro"
fi

docker_args=(
  run --detach --init --pull=never
  --name "$NAME"
  -p "$BIND:$PORT:8000"
  --gpus "\"device=$GPUS\""
  -v "$vol"
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID
  -e HF_HUB_OFFLINE=1
  -e HF_HUB_DISABLE_TELEMETRY=1
  -e DO_NOT_TRACK=1
)
if [[ -n "${LLM_MANAGER_OWNER:-}" ]]; then
  docker_args+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER")
fi
docker_args+=("$IMAGE" /opt/llama.cpp/build/bin/llama-server "${server_args[@]}")

if [[ "$mode" == --print-config ]]; then
  python3 - "$IMAGE" "${docker_args[@]}" <<'PY'
import json, sys
print(json.dumps({'image': sys.argv[1], 'command': sys.argv[2:]}, indent=2))
PY
  exit 0
fi

docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo 'Missing engine image. Run --build first.' >&2; exit 1; }
required_files=("$WEIGHT")
[[ "$USE_MMPROJ" == off ]] || required_files+=("$MMPROJ")
[[ "$DRAFT" == off ]] || required_files+=("$DRAFT_GGUF")
for file in "${required_files[@]}"; do
  [[ -s "$ROOT/$file" ]] || { echo "Missing $ROOT/$file; run --prepare first." >&2; exit 1; }
done

exec docker "${docker_args[@]}"