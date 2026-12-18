#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
model_dir="$root/models/Qwen3-8B"
repo=Qwen/Qwen3-8B
revision=b968826d9c46dd6066d109eabc6255188de91218
image=vllm/vllm-openai@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34
manifest=(
  'model-00001-of-00005.safetensors 3996250744 31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f'
  'model-00002-of-00005.safetensors 3993160032 5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282'
  'model-00003-of-00005.safetensors 3959604768 c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836'
  'model-00004-of-00005.safetensors 3187841392 b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a'
  'model-00005-of-00005.safetensors 1244659840 20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff'
  'tokenizer.json 11422654 aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'
  'model.safetensors.index.json 32878 -'
  'config.json 728 -'
  'generation_config.json 239 -'
  'merges.txt 1671853 -'
  'tokenizer_config.json 9732 -'
  'vocab.json 2776833 -'
  'LICENSE 11343 -'
)
die() { printf '[qwen3-8b] %s\n' "$*" >&2; exit 1; }
usage() { printf '%s\n' 'Usage: qwen3-8b.sh [--build | --prepare]'; }
[[ $# -le 1 ]] || die "$(usage)"
mode=${1:-launch}
case "$mode" in
  --help|-h) usage; exit 0 ;;
  --build)
    docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
    exit 0 ;;
  launch|--prepare) ;;
  *) die "$(usage)" ;;
esac

files=()
needed=0
for row in "${manifest[@]}"; do
  read -r file size digest <<< "$row"
  if [[ ! -f "$model_dir/$file" || $(stat -Lc %s -- "$model_dir/$file") != "$size" ]]; then
    files+=("$file")
    needed=$((needed + size))
  fi
done
if [[ "$mode" == --prepare ]]; then
  if (( needed > 0 )); then
    command -v hf >/dev/null || die 'Install the Hugging Face hf CLI first.'
    mkdir -p -- "$model_dir"
    available=$(df -B1 --output=avail "$model_dir" | awk 'NR==2 {print $1}')
    (( available >= needed + 1073741824 )) || die 'Insufficient free space for weights plus 1 GiB headroom.'
    HF_HUB_OFFLINE=0 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 hf download "$repo" "${files[@]}" \
      --revision "$revision" --local-dir "$model_dir" --max-workers 2
  fi
  for row in "${manifest[@]}"; do
    read -r file size digest <<< "$row"
    [[ -f "$model_dir/$file" && $(stat -Lc %s -- "$model_dir/$file") == "$size" ]] || die "Missing or wrong size: $file"
    if [[ "$digest" != - ]]; then
      printf '%s  %s\n' "$digest" "$model_dir/$file" | sha256sum --check --status || die "SHA-256 mismatch: $file"
    fi
  done
  docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
  printf '[qwen3-8b] Pinned snapshot verified: %s\n' "$model_dir"
  exit 0
fi
(( needed == 0 )) || die 'Missing or incomplete model files. Run --prepare on the host.'
docker image inspect "$image" >/dev/null 2>&1 || die 'Missing local image. Run --build on the host.'
gpus=${GPUS:-${GPU:-0,1}}
[[ "$gpus" =~ ^[^,]+(,[^,]+)?$ ]] || die 'Set GPUS to one or two GPU identifiers.'
tp=1
if [[ "$gpus" == *,* ]]; then
  [[ "${gpus%,*}" != "${gpus#*,}" ]] || die 'GPUS must name different GPUs.'
  tp=2
fi
labels=()
if [[ -n ${LLM_MANAGER_OWNER:-} ]]; then labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER"); fi
exec docker run --detach --init --pull=never --name "${NAME:-qwen3-8b}" "${labels[@]}" \
  --gpus "\"device=$gpus\"" --ipc=host -p "${BIND:-0.0.0.0}:${PORT:-8000}:8000" \
  -e "NCCL_P2P_LEVEL=${NCCL_P2P_LEVEL:-PHB}" -e HF_HUB_OFFLINE=1 \
  -v "$model_dir:/models/qwen3-8b:ro" "$image" /models/qwen3-8b \
  --served-model-name Qwen/Qwen3-8B --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size "$tp" --dtype bfloat16 --max-model-len "${CTX:-8192}" --max-num-seqs 1 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" --enforce-eager
