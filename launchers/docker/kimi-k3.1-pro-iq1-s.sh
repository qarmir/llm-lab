#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
model_dir=${MODEL_DIR:-$root/models/Kimi-K3.1-Pro-GGUF}
repo=KarLexAI/Kimi-K3.1-Pro-GGUF
revision=0f362b9a0f7072f21571972189142a9ad219811b
engine_revision=d3178706c44cca43ac5f4c37b60715f9aa254938
image=ghcr.io/ggml-org/llama.cpp@sha256:65ff7e3c92332ddce51a755b4f00533338ddb19e0faeb99c0a28d72a078419ae
api_id=kimi-k3.1-pro-iq1-s
quant=KLX-IQ1_S
manifest=(
  '44784790784 8fd58bbea98fd024bea81a95ebd8e78c04c8273ce912a025022e52e56b68485a'
  '44777866880 11b5dac76441af0445ddb1ac60d5c03999b12baa6050ca5f0799da621d781854'
  '43544741536 e255a8364afc91964e290c331deaabf5e919c4fd01cf1a5065b3b65af8912a5c'
  '44315445024 5ea545127cf6680a4d3946062bb87be627349b419bde1069a7cfc59d2538b474'
  '44315445024 c45a36e4908aef9b5bb35381e53e6ba29226b5006ab8fd316d542e5d1c3639e4'
  '44315445024 fd473fa6e6ac6d28750b21a2338207a01f613c2f0738ed03e46d91cdf25e88e4'
  '44315445024 e3d72fb1a93caab910af70fd4cda0755fcad7041109ce9eb12423ce106dfdd53'
  '44315445024 b7db5a8eff0f7441fd9ad62ca226a9e3275488fe9e5894e2067cffccf3e3b8b8'
  '44315445024 b39cbab4534c5a2a3948b9ba4ae655c1b68da55159670672f659147fa5822ffd'
  '44315445024 3ab8bc88300b564e07f6306a81aa5cefc1d897d602613d3e71c0c49fd1e003b5'
  '44315445024 7ff2b72b339a4acd756a8b35d2bb5f041e3a4d259a2fe667f8647aa72741d7e9'
  '44315445024 ef4eedf84ae8f35fe2af853d75e016f574137978bca2d44fef4c12c3fbc1c904'
  '44970175904 9a207a35e394a91aecd9fe15414d42ab182d7362f214e84f5a19c474415ca69f'
  '15760763008 68ad7848285504418db40db55328e6a6d73de930d68bf8059afc81f9d9b5149b'
)
shards=${#manifest[@]}
ctx=${CTX:-8192}
gpu_layers=${GPU_LAYERS:-24}
gpus=${GPUS:-0,1}
name=${NAME:-kimi-k3-1-pro-iq1-s}
bind=${BIND:-0.0.0.0}
port=${PORT:-8000}

die() { printf '[kimi] %s\n' "$*" >&2; exit 1; }
usage() { printf '%s\n' 'Usage: kimi-k3.1-pro-iq1-s.sh [--build | --prepare | --print-config]'; }
[[ $# -le 1 ]] || die "$(usage)"
mode=${1:-launch}
case "$mode" in
  --help|-h) usage; exit 0 ;;
  --build|--pull-image)
    docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
    exit 0 ;;
  --print-config|--prepare|launch) ;;
  *) die "$(usage)" ;;
esac

weights_bytes=0
for row in "${manifest[@]}"; do weights_bytes=$((weights_bytes + ${row%% *})); done

if [[ "$mode" == --print-config ]]; then
  exec python3 -c '
import json, sys
(repo, revision, engine, image, model_dir, api_id, quant, shards, size,
 ctx, layers, gpus, name, bind, port) = sys.argv[1:]
print(json.dumps(dict(repo=repo, revision=revision, engine_revision=engine, image=image,
    model_dir=model_dir, api_id=api_id, quant=quant, shards=int(shards), weights_bytes=int(size),
    context=int(ctx), gpu_layers=int(layers), gpus=gpus, name=name, bind=bind, port=int(port),
    parallel=3, kv_unified=True, cpu_moe=True, split_mode="layer", cuda_p2p=True, load_mode="none", lazy_mode="off"), indent=2))
' "$repo" "$revision" "$engine_revision" "$image" "$model_dir" "$api_id" "$quant" "$shards" \
    "$weights_bytes" "$ctx" "$gpu_layers" "$gpus" "$name" "$bind" "$port"
fi

paths=()
missing=()
needed=0
for i in "${!manifest[@]}"; do
  printf -v file '%s/Kimi-K3.1-Pro-%s-%05d-of-%05d.gguf' "$quant" "$quant" "$((i+1))" "$shards"
  paths+=("$file")
  size=${manifest[i]%% *}
  if [[ ! -f "$model_dir/$file" || $(stat -Lc %s -- "$model_dir/$file") != "$size" ]]; then
    missing+=("$file")
    needed=$((needed + size))
  fi
done

if [[ "$mode" == --prepare ]]; then
  if (( needed > 0 )); then
    command -v hf >/dev/null || die 'Install the Hugging Face hf CLI first.'
    mkdir -p -- "$model_dir"
    available=$(df -B1 --output=avail -- "$model_dir" | awk 'NR==2 {print $1}')
    (( available >= needed + 1073741824 )) || die 'Insufficient free space for weights plus 1 GiB headroom.'
    HF_HUB_OFFLINE=0 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 hf download "$repo" "${missing[@]}" \
      --revision "$revision" --local-dir "$model_dir" --max-workers 2
  fi
  for i in "${!manifest[@]}"; do
    file="$model_dir/${paths[i]}"
    read -r size digest <<< "${manifest[i]}"
    [[ -f "$file" && $(stat -Lc %s -- "$file") == "$size" ]] || die "Missing or wrong size: $file"
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status || die "SHA-256 mismatch: $file"
  done
  printf '[kimi] Verified all %s shards: %s\n' "$shards" "$model_dir"
  exit 0
fi

(( needed == 0 )) || die 'Missing or incomplete GGUF shards. Run --prepare on the host.'
docker image inspect "$image" >/dev/null 2>&1 || die 'Missing local image. Run --build on the host.'
[[ $(docker info --format '{{.CgroupVersion}} {{.SwapLimit}}') == '2 true' ]] || die 'RAM-only launch requires Docker cgroup v2 with swap limits.'

read -r total_kib available_kib < <(awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2} END {print t,a}' /proc/meminfo)
reserve=$((16 * 1024 * 1024 * 1024))
(( available_kib * 1024 >= weights_bytes + reserve )) || die 'Not enough available RAM for weights plus 16 GiB of headroom.'
memory_bytes=$((total_kib * 1024 - reserve))

model_dir=$(realpath -e -- "$model_dir")
[[ "$model_dir" != *,* ]] || die 'MODEL_DIR must not contain commas (Docker mount syntax).'
labels=()
if [[ -n ${LLM_MANAGER_OWNER:-} ]]; then labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER"); fi

exec docker run --detach --init --pull never --name "$name" "${labels[@]}" \
  --gpus "\"device=$gpus\"" --memory "$memory_bytes" --memory-swap "$memory_bytes" \
  -e GGML_CUDA_P2P=1 \
  --publish "$bind:$port:8080" --mount "type=bind,source=$model_dir,target=/models/kimi,readonly" \
  "$image" --model "/models/kimi/${paths[0]}" --alias "$api_id" --host 0.0.0.0 --port 8080 \
  --ctx-size "$ctx" --parallel 3 --kv-unified --batch-size 512 --ubatch-size 128 --jinja \
  --cpu-moe --split-mode layer --gpu-layers "$gpu_layers" --fit off --load-mode none --lazy-mode off
