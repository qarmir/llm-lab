#!/usr/bin/env bash
set -euo pipefail

# Project Maya's GGUF packer indexes the Unsloth shards in place.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
maya_ref=v1.2.19
maya_commit=f8cbd3e0ba75bd661664dc146ea64ec5ea1017fb
image_repo=project-maya-sm86
image="$image_repo:${maya_ref#v}-cuda13"
py=/opt/maya/.venv/bin/python
model_dir=${MODEL_DIR:-$root/models/DeepSeek-V4.1-Flash-1214-GGUF}
die() { printf '[deepseek-1214-maya] %s\n' "$*" >&2; exit 1; }
quant=${1:-}
case "$quant" in
  UD-IQ1_M)
    slug=iq1-m
    parallel=3
    tp=2
    # Nine GGUF expert blocks require a 5+4 split across the two GPUs.
    # The HIP_PEER_AR settings also enable peer transfers in Maya's CUDA build.
    quant_env='"MAYA_DS4_TP_GGUF_UNEVEN": "1", "MAYA_DS4_TP_ERROR": "1",
    "MAYA_DS4_HIP_PEER_AR": "1", "MAYA_DS4_HIP_PEER_AR_DECODE": "2"'
    min_ram_gib=264
    shard_manifest=(
      '5782365 0043c09c0d63783321477d5fafd0193f005630fb1c57e949b491e33548cbb183'
      '49707334240 36bc7270971093bad1e2300ef99302121973e85c5b124c96bbc5608fa4f406eb'
      '49292779104 630f1151db692d98b0f40d3c24c780233f741e5de2be0379454b51c57e3e3dc4'
      '40803169120 0d67a5048cb6c18923149553d6690c5baf0b7fa4870aaf356b88d43ffd06e751'
      '110595290592 64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371'
    )
    ;;
  UD-Q2_K_XL)
    slug=q2-k-xl
    parallel=3
    tp=1
    quant_env='"DS4_SPLIT": "20,20"'
    min_ram_gib=342
    shard_manifest=(
      '5782365 e26321148a0e05090dd88e49c97b002ab4eb4f1549430bdbc8f5198eb8dd4af2'
      '48556572320 318e9ebce04fa2311b245caf8b9ed8ff5109bb2d391728210e3925e455d1dad5'
      '49676109472 d1dc03f318e59c99fe8e914aca71167ed054ff2fcdba9640e108aa55297225d5'
      '49739174048 7b39913467f8da6fa0e40c40d06bae14af3473ef0445be823fc0590becc77408'
      '49896202912 56f1a7b5dba8d7eb872da03682d05229ee0e3a820c83c713857b21f90f11151a'
      '1747692448 fa9f09c83bb866e6a3eb503503cbed295bdc7fd338880090bdb8deac2b6a8b89'
      '135172021792 375dbff362ece43a40ff6254868857764fc7d6e496b8eab825a55649e674f1ef'
    )
    ;;
  *) die 'Choose a quant-specific Maya launcher.' ;;
esac
shift

pack="$quant/maya-ds4"
companions=maya-companions
weights_repo=unsloth/DeepSeek-V4.1-Flash-1214-GGUF
weights_revision=d84dcdef7b153330554f89c54070152486b12b8f
companion_repo=peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF
companion_revision=fc831292f2de1db914235bf9ee4651504b2ccbba
api_id=deepseek-v4.1-flash-1214-ud-$slug
ctx=${CTX:-600000}
chunk=${CHUNK:-1024}
dspark=${DSPARK:-on}
gpus=${GPUS:-0,1}
name=${NAME:-deepseek-v41-1214-$slug-maya}
bind=${BIND:-0.0.0.0}
port=${PORT:-8000}
jobs=${JOBS:-4}

shards=()
for i in "${!shard_manifest[@]}"; do
  printf -v shard 'DeepSeek-V4.1-Flash-1214-%s-%05d-of-%05d.gguf' "$quant" "$((i + 1))" "${#shard_manifest[@]}"
  shards+=("$shard")
done
companion_manifest=(
  '4251725568 eaed5796673b77b0b59fec15c05fa29e85dbecebbe6c8251cad0cf51043e8b9b dspark/dspark-xs2.bin'
  '99146 56d47ad12d6548a8d3d50a79be96451411f18d5b77064de7b8544bb2da22988f dspark/dspark-xs2.json'
  '970536960 7933b9cc8c44b3965e3cdf627e7060ab7354c19b053333547241ba92d011b359 vision/vision.bin'
  '19786 fa968b76e39e749f7d4a7095eaaceb2b9f38ac1a1844fa77521a6d76c7bdaedb vision/vision.json'
)
usage() {
  cat <<EOF
Usage: deepseek-v4.1-flash-1214-ud-$slug-maya.sh [--build | --prepare | --print-config]
  --build         Build Project Maya v1.2.19 in Docker (CUDA 13, sm_86).
  --prepare       Fetch missing $quant shards and Maya's vision/DSpark files,
                  verify hashes, and build the tensor index without copying weights.
  --print-config  Print the server JSON without starting Docker.
  no arguments    Start from prepared local assets.

Settings: CTX=600000 CHUNK=1024 DSPARK=on (or off) GPUS=0,1 PORT=8000 BIND=0.0.0.0.
Tensor parallel size: $tp. After startup weights stay in RAM and VRAM.
EOF
}
[[ $# -le 1 ]] || die "$(usage)"
mode=${1:-launch}
case "$mode" in
  -h|--help) usage; exit 0 ;;
  --build|--prepare|--print-config|launch) ;;
  *) die "$(usage)" ;;
esac

print_config() {
  local draft_mode=$dspark
  local parallel_args=
  if [[ "$draft_mode" == off ]]; then draft_mode=none; fi
  if (( parallel > 1 )); then parallel_args=", \"--parallel\", \"$parallel\""; fi
  cat <<EOF
{
  "exe": "/opt/maya/build/maya-ds4",
  "cwd": "/opt/maya",
  "model_name": "$api_id",
  "tokenizer": "/models/$pack/tokenizer",
  "gpu": [0, 1],
  "parallel": $parallel,
  "sampling": {"temperature": 1.0, "top_p": 1.0},
  "reasoning_effort": "high",
  "thinking_budget": 0,
  "args": ["--pack", "/models/$pack", "--max-context", "$ctx", "--tp", "$tp", "--mmap-experts", "off", "--ssd-cache", "off", "--dspark", "$draft_mode", "--prefill-chunk", "$chunk", "--reserve-mib", "2048", "--verbose"$parallel_args],
  "env": {$quant_env, "DS4_REQUIRE_ALL_RAM": "1", "DS4_ENGRAM_RAM": "1", "DS4_BORROW": "0", "MAYA_DS4_LATE_MB": "128"}
}
EOF
}
if [[ "$mode" == launch || "$mode" == --print-config ]]; then
  [[ "$ctx" =~ ^[1-9][0-9]{0,6}$ ]] && (( ctx <= 1048576 )) || die 'CTX must be in 1..1048576.'
  [[ "$chunk" =~ ^[1-9][0-9]{0,3}$ ]] && (( chunk <= 8192 && chunk <= ctx )) || die 'CHUNK must be at most 8192 and no larger than CTX.'
  [[ "$dspark" == on || "$dspark" == off ]] || die 'DSPARK must be on or off.'
  [[ "$gpus" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ && "${gpus%,*}" != "${gpus#*,}" ]] || die 'GPUS must contain two different GPU indices.'
  [[ "$port" =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 )) || die 'PORT must be in 1..65535.'
fi
if [[ "$mode" == --print-config ]]; then print_config; exit; fi

if [[ "$mode" == --build ]]; then
  if docker image inspect "$image" >/dev/null 2>&1; then exit 0; fi
  docker buildx version >/dev/null || die 'Docker Buildx is required.'
  [[ "$jobs" =~ ^[1-9][0-9]?$ ]] || die 'JOBS must be in 1..99.'
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/deepseek-maya-build.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  git clone --quiet --depth 1 --branch "$maya_ref" https://github.com/mw00/project-maya.git "$tmp/maya"
  [[ $(git -C "$tmp/maya" rev-parse HEAD) == "$maya_commit" ]] || die "Unexpected commit for $maya_ref."
  DOCKER_BUILDKIT=1 "$tmp/maya/docker/build.sh" --ref "$maya_ref" --cuda 13 --archs 86 --image "$image_repo" --jobs "$jobs"
  exit
fi

docker image inspect "$image" >/dev/null 2>&1 || die 'Run --build on the host first.'
if [[ "$mode" == --prepare ]]; then mkdir -p -- "$model_dir"; fi
model_dir=$(realpath -e -- "$model_dir") || die 'Missing model directory.'
[[ "$model_dir" != *,* ]] || die 'MODEL_DIR must not contain commas.'

check_size() {
  [[ -f "$model_dir/$1" && $(stat -Lc %s -- "$model_dir/$1") == "$2" ]]
}
verify_hash() {
  printf '%s  %s\n' "$2" "$model_dir/$1" | sha256sum --check --status || die "SHA-256 mismatch: $1"
}
pack_ready() {
  local path
  for path in ds4.txt tensors.txt engram.bin tokenizer/tokenizer.json; do
    [[ -s "$1/$path" ]] || return 1
  done
  grep -q '^vision\.num_hidden_layers ' "$1/ds4.txt" && grep -q '^t mtp\.0\.' "$1/tensors.txt"
}
download_missing() {
  local repo=$1 revision=$2 destination=$3 needed=$4 hf_cli free
  shift 4
  (( needed > 0 )) || return 0
  hf_cli=$(command -v hf || true)
  if [[ -z "$hf_cli" && -x "$root/.venv/bin/hf" ]]; then hf_cli="$root/.venv/bin/hf"; fi
  [[ -n "$hf_cli" ]] || die 'Install the Hugging Face hf CLI first.'
  free=$(df -B1 --output=avail -- "$model_dir" | awk 'NR==2 {print $1}')
  (( free >= needed + 1073741824 )) || die "Not enough disk space for $repo plus 1 GiB."
  HF_HUB_OFFLINE=0 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 "$hf_cli" download "$repo" "$@" \
    --revision "$revision" --local-dir "$destination" --max-workers 2
}

if [[ "$mode" == --prepare ]]; then
  exec 9>"$model_dir/.maya-prepare.lock"
  flock 9
  missing=()
  needed=0
  for i in "${!shards[@]}"; do
    path="$quant/${shards[i]}"
    read -r size hash <<< "${shard_manifest[i]}"
    if ! check_size "$path" "$size"; then
      missing+=("$path")
      needed=$((needed + size))
    fi
  done
  download_missing "$weights_repo" "$weights_revision" "$model_dir" "$needed" "${missing[@]}"
fi

for i in "${!shards[@]}"; do
  path="$quant/${shards[i]}"
  read -r size hash <<< "${shard_manifest[i]}"
  check_size "$path" "$size" || die "Missing or incomplete shard: $path. Run --prepare."
  if [[ "$mode" == --prepare ]]; then verify_hash "$path" "$hash"; fi
done

if [[ "$mode" == --prepare ]]; then
  missing=()
  needed=0
  for row in "${companion_manifest[@]}"; do
    read -r size hash path <<< "$row"
    if ! check_size "$companions/$path" "$size"; then
      missing+=("$path")
      needed=$((needed + size))
    fi
  done
  download_missing "$companion_repo" "$companion_revision" "$model_dir/$companions" "$needed" "${missing[@]}"
fi

for row in "${companion_manifest[@]}"; do
  read -r size hash path <<< "$row"
  check_size "$companions/$path" "$size" || die "Missing or incomplete companion: $path. Run --prepare."
  if [[ "$mode" == --prepare ]]; then verify_hash "$companions/$path" "$hash"; fi
done

if [[ "$mode" == --prepare ]]; then
  if pack_ready "$model_dir/$pack"; then exit 0; fi
  [[ ! -e "$model_dir/$pack" && ! -L "$model_dir/$pack" ]] || die "Move the incomplete pack aside: $model_dir/$pack"
  tmp=$(mktemp -d "$model_dir/$quant/.maya-ds4.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$model_dir,target=/models,readonly" \
    --mount "type=bind,source=$tmp,target=/pack" "$image" \
    "$py" /opt/maya/tools/ds4/pack_gguf.py --model "/models/$quant" --out /pack \
    --vision "/models/$companions/vision" --drafter "/models/$companions/dspark/dspark-xs2.json" \
    --shards "${shards[@]}"
  pack_ready "$tmp" || die 'Pack did not include vision and DSpark.'
  mv -T -- "$tmp" "$model_dir/$pack"
  exit
fi

pack_ready "$model_dir/$pack" || die 'Missing Maya pack. Run --prepare on the host first.'
[[ $(docker info --format '{{.CgroupVersion}} {{.SwapLimit}}') == '2 true' ]] || die 'Requires Docker cgroup v2 with swap limits.'
read -r total_kib available_kib < <(awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2} END {print t,a}' /proc/meminfo)
(( available_kib >= min_ram_gib * 1024 * 1024 )) || die "Requires at least $min_ram_gib GiB of available RAM."
memory_bytes=$(((total_kib - 24 * 1024 * 1024) * 1024))
labels=()
if [[ -n ${LLM_MANAGER_OWNER:-} ]]; then labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER"); fi

exec docker run --detach --init --pull=never --name "$name" "${labels[@]}" \
  --gpus "\"device=$gpus\"" --ulimit memlock=-1:-1 \
  --memory "$memory_bytes" --memory-swap "$memory_bytes" -p "$bind:$port:8080" \
  --mount "type=bind,source=$model_dir,target=/models,readonly" \
  -e MAYA_API_KEY -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e HF_HUB_OFFLINE=1 \
  -e "DEEPSEEK_CONFIG_JSON=$(print_config)" \
  "$image" /bin/sh -ec '
    [ "$(cat /sys/fs/cgroup/memory.swap.max)" = 0 ] || { echo "Container swap is enabled" >&2; exit 1; }
    printf "%s\n" "$DEEPSEEK_CONFIG_JSON" > /run/deepseek-config.json
    unset DEEPSEEK_CONFIG_JSON
    exec "$@"
  ' deepseek-noswap "$py" /opt/maya/serve/server.py --engine maya \
  --config /run/deepseek-config.json --host 0.0.0.0 --port 8080
