#!/usr/bin/env bash
set -euo pipefail

# DeepSeek-V4.1-Flash-1017 Maya-XS, Maya v1.1.91, 2x RTX 3090.
MAYA_REF=v1.1.91
MAYA_COMMIT=ecda34a84d511afac9f03cecb7d011bd519fd714
IMAGE_REPO=project-maya-sm86
IMAGE="$IMAGE_REPO:1.1.91-cuda13"
PY=/opt/maya/.venv/bin/python
MODEL_DIR="${MODEL_DIR:-/mnt/llm/models/DeepSeek-V4.1-Flash-1017/Maya-XS}"
CTX="${CTX:-524288}"
CHUNK="${CHUNK:-1024}"
GPUS="${GPUS:-0,1}"
PORT="${PORT:-8000}"
BIND="${BIND:-0.0.0.0}"
NAME="${NAME:-deepseek-v41-flash}"
JOBS="${JOBS:-4}"
# Start with the extra reserve Maya measured on this host. In auto mode,
# persist measurements outside the read-only model pack.
LATE_MB="${LATE_MB:-128}"
STATE_VOLUME="${STATE_VOLUME:-llm-lab-deepseek-maya-state}"

usage() {
  cat <<'EOF'
Usage: deepseek-v4.1-flash.sh [--build | --prepare | --print-config]
  --build         Build the pinned Maya Docker image for sm_86 (no weights needed).
  --prepare       Build the Maya pack from three Maya-XS v2 GGUFs and two Engram GGUFs in MODEL_DIR.
  --print-config  Print the launch JSON without starting Docker.
  no arguments    Start the API in a detached container. Use docker logs -f to follow it.

Launch is RAM/VRAM-only for weights after startup: no expert disk fallback,
both Engram tables locked in RAM, and no container swap. Cold start reads GGUFs.
Requires at least 230 GiB of available host RAM and Docker on cgroup v2.

MODEL_DIR defaults to /mnt/llm/models/DeepSeek-V4.1-Flash-1017/Maya-XS.
To download the text-only shards yourself on a disk with room for 278.1 GB (259.0 GiB) plus a margin:
  hf download peasantsmith/DeepSeek-V4.1-Flash-1017-Maya-GGUF \
    --revision 928ffcc3b0497f1d2f356d87ed17a1b8641bd382 \
    --include 'Maya-XS/*.gguf' --local-dir /path/to/DeepSeek-V4.1-Flash-1017
Then set MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017/Maya-XS for --prepare and launch.
Settings: CTX=524288 CHUNK=1024 GPUS=0,1 PORT=8000 BIND=0.0.0.0 NAME=deepseek-v41-flash JOBS=4.
LATE_MB=128 adds that many MiB per GPU on top of the 1280 MiB reserve.
Set LATE_MB=auto to calibrate and persist the result in STATE_VOLUME (llm-lab-deepseek-maya-state).
MAYA_API_KEY is optional. Without it, anyone who can reach the port can use the API.
For local-only launch, set BIND=127.0.0.1.
EOF
}
die() { printf '[deepseek] %s\n' "$*" >&2; exit 1; }

[[ $# -le 1 ]] || die 'Expected at most one option; see --help.'
mode=${1:-launch}
case "$mode" in
  -h|--help) usage; exit 0 ;;
  launch|--build|--prepare|--print-config) ;;
  *) die 'Unknown option; see --help.' ;;
esac

print_config() {
  local late_override=''
  if [[ "$LATE_MB" != auto ]]; then
    late_override="\"MAYA_DS4_LATE_MB\": \"$LATE_MB\", "
  fi
  cat <<EOF
{
  "exe": "/opt/maya/build/maya-ds4",
  "cwd": "/opt/maya",
  "model_name": "deepseek-v4.1-flash",
  "tokenizer": "/models/maya-ds4/tokenizer",
  "gpu": [0, 1],
  "parallel": 1,
  "sampling": {"temperature": 1.0, "top_p": 1.0},
  "reasoning_effort": "high",
  "thinking_budget": 0,
  "args": ["--pack", "/models/maya-ds4", "--max-context", "$CTX", "--tp", "2", "--mmap-experts", "off", "--ssd-cache", "off", "--dspark", "off", "--prefill-chunk", "$CHUNK", "--reserve-mib", "1280", "--verbose"],
  "env": {${late_override}"MAYA_DS4_LATE_FILE": "/var/lib/maya-state/vram-late.txt", "DS4_REQUIRE_ALL_RAM": "1", "DS4_ENGRAM_RAM": "1", "MAYA_DS4_HIP_PEER_AR": "0", "MAYA_DS4_PEER_VMM": "0", "DS4_AR_P2P": "0"}
}
EOF
}

if [[ "$mode" == launch || "$mode" == --print-config ]]; then
  [[ "$CTX" =~ ^[1-9][0-9]{0,6}$ ]] && (( CTX <= 1048576 )) || die 'CTX must be in 1..1048576.'
  [[ "$CHUNK" =~ ^[1-9][0-9]{0,3}$ ]] && (( CHUNK <= 8192 && CHUNK <= CTX )) || die 'CHUNK must be at most 8192 and no larger than CTX.'
  [[ "$GPUS" =~ ^(0|[1-9][0-9]*),(0|[1-9][0-9]*)$ ]] && [[ "${GPUS%,*}" != "${GPUS#*,}" ]] || die 'GPUS must name two different Docker GPU indices, e.g. 0,1.'
  [[ "$PORT" =~ ^[1-9][0-9]{0,4}$ ]] && (( PORT <= 65535 )) || die 'PORT must be in 1..65535.'
  [[ "$LATE_MB" == auto || "$LATE_MB" =~ ^(0|[1-9][0-9]{0,5})$ ]] || die 'LATE_MB must be auto or a non-negative integer (up to 999999 MiB).'
  [[ "$STATE_VOLUME" =~ ^[[:alnum:]][[:alnum:]_.-]+$ ]] || die 'Invalid Docker state volume name.'

fi
if [[ "$mode" == --print-config ]]; then print_config; exit; fi
command -v docker >/dev/null || die 'Docker is required.'

ensure_image() (
  if docker image inspect "$IMAGE" >/dev/null 2>&1; then return; fi
  [[ "${DOCKER_BUILDKIT:-1}" != 0 ]] && docker buildx version >/dev/null 2>&1 || die 'Enable Docker BuildKit and install Buildx for the first build (Ubuntu package: docker-buildx).'
  export DOCKER_BUILDKIT=1
  [[ "$JOBS" =~ ^[1-9][0-9]?$ ]] || die 'JOBS must be a positive integer (1..99).'
  command -v git >/dev/null && command -v python3 >/dev/null || die 'git and python3 are required to build the image.'
  tmp=$(mktemp -d "${TMPDIR:-/tmp}/deepseek-maya-src.XXXXXXXX")
  trap 'rm -rf -- "$tmp"' EXIT
  git clone --quiet --depth 1 --branch "$MAYA_REF" https://github.com/mw00/project-maya.git "$tmp/maya"
  [[ $(git -C "$tmp/maya" rev-parse HEAD) == "$MAYA_COMMIT" ]] || die "Unexpected commit for $MAYA_REF."
  "$tmp/maya/docker/build.sh" --ref "$MAYA_REF" --cuda 13 --archs 86 --image "$IMAGE_REPO" --jobs "$JOBS"
)

if [[ "$mode" == --build ]]; then ensure_image; exit; fi

pack="$MODEL_DIR/maya-ds4"
if [[ "$mode" == --prepare ]]; then
  shards=(DeepSeek-V4.1-Flash-1017-Maya-XS-v2-IQ1_S-{00001,00002,00003}-of-00003.gguf)
  engram=(DeepSeek-V4.1-Flash-1017-Maya-XS-IQ1_S-{00004,00005}-of-00005.gguf)
  sizes=(47993866016 47421853600 21422979296 80641295472 80643503412)
  files=("${shards[@]}" "${engram[@]}")
  for i in "${!files[@]}"; do
    file="$MODEL_DIR/${files[i]}"
    [[ -f "$file" ]] || die "Missing shard: $file (see --help)."
    [[ $(stat -Lc %s -- "$file") == "${sizes[i]}" ]] || die "Unexpected size: $file (expected ${sizes[i]} bytes)."
  done
else
  # Leave room for the host and give the workload a hard no-swap cgroup.
  read -r total_kib available_kib < <(awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2} END {print t,a}' /proc/meminfo)
  (( available_kib >= 230 * 1024 * 1024 )) || die "RAM-only launch requires at least 230 GiB available; found $((available_kib / 1024 / 1024)) GiB."
  [[ $(docker info --format '{{.CgroupVersion}}') == 2 ]] || die 'RAM-only launch requires Docker cgroup v2 to verify no swap.'
  memory_bytes=$(((total_kib - 8 * 1024 * 1024) * 1024))
  for file in ds4.txt tensors.txt engram.bin tokenizer/vocab.json tokenizer/merges.txt tokenizer/tokenizer.json; do
    [[ -s "$pack/$file" ]] || die "Missing $pack/$file. Download the shards and run --prepare (see --help)."
  done
  if docker container inspect "$NAME" >/dev/null 2>&1; then
    die "Container $NAME already exists. Stop or rename it before starting another."
  fi
fi
MODEL_DIR=$(realpath -e -- "$MODEL_DIR")
[[ "$MODEL_DIR" != *,* ]] || die 'MODEL_DIR must not contain commas (Docker bind-mount syntax).'
ensure_image

if [[ "$mode" == --prepare ]]; then
  # Separate the old Engram shards from the v2 trunk without duplicating any GGUF data.
  engram_dir="$MODEL_DIR/.maya-xs-engram"
  [[ ! -L "$engram_dir" ]] || die "$engram_dir must be a local directory, not a symlink."
  mkdir -p -- "$engram_dir"
  for file in "${engram[@]}"; do
    link="$engram_dir/$file"
    if [[ -L "$link" && $(readlink -- "$link") == "../$file" ]]; then continue; fi
    ln -sT -- "../$file" "$link"
  done
  # The pack references /models, not host paths.
  exec docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" \
    --mount "type=bind,source=$MODEL_DIR,target=/models" "$IMAGE" \
    "$PY" /opt/maya/tools/ds4/pack_gguf.py --model /models --out /models/maya-ds4 \
    --engram /models/.maya-xs-engram --shards "${shards[@]}"
fi

labels=()
if [[ -n "${LLM_MANAGER_OWNER:-}" ]]; then
  labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER")
fi
docker run --detach --init --pull=never --name "$NAME" "${labels[@]}" \
  --gpus "\"device=$GPUS\"" --ulimit memlock=-1:-1 \
  --memory "$memory_bytes" --memory-swap "$memory_bytes" \
  -p "$BIND:$PORT:8080" \
  --mount "type=bind,source=$MODEL_DIR,target=/models,readonly" \
  --mount "type=volume,source=$STATE_VOLUME,target=/var/lib/maya-state" \
  -e MAYA_API_KEY -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e HF_HUB_OFFLINE=1 \
  -e "DEEPSEEK_CONFIG_JSON=$(print_config)" \
  "$IMAGE" /bin/sh -ec '
    if [ "$(cat /sys/fs/cgroup/memory.swap.max)" != 0 ]; then
      echo "[deepseek] Refusing to start: container swap is not disabled." >&2
      exit 1
    fi
    printf "%s\n" "$DEEPSEEK_CONFIG_JSON" > /run/deepseek-config.json
    unset DEEPSEEK_CONFIG_JSON
    exec "$@"
  ' deepseek-noswap "$PY" /opt/maya/serve/server.py --engine maya \
  --config /run/deepseek-config.json --host 0.0.0.0 --port 8080
printf '[deepseek] API: http://%s:%s/v1 (after model load)\n' "$BIND" "$PORT" >&2
printf '[deepseek] Logs: docker logs -f %s\n' "$NAME" >&2
