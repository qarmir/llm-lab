#!/usr/bin/env bash
set -euo pipefail

# Shared launcher for DeepSeek-V4.1-Flash-1214 Unsloth GGUF quants.
# Weights live in ./models and are bind-mounted read-only; they are NOT part of
# the image. The image builds the pinned engine from a self-contained context
# (see deepseek-v4.1-flash-1214/Dockerfile) so engine compiles are cached
# independently of this script.
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
model_dir=${MODEL_DIR:-$root/models/DeepSeek-V4.1-Flash-1214-GGUF}
repo=unsloth/DeepSeek-V4.1-Flash-1214-GGUF
revision=d84dcdef7b153330554f89c54070152486b12b8f
build_ctx=$root/launchers/docker/deepseek-v4.1-flash-1214
image=${IMAGE:-deepseek-v41-1214-llama:sm86-cuda13}
dspark_file=dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf
mmproj_file=mmproj-BF16.gguf

die() { printf '[deepseek-1214] %s\n' "$*" >&2; exit 1; }
quant=${1:-}
[[ -n "$quant" ]] || die 'Choose a quant-specific launcher.'
shift

# "size sha256 path" per file, paths relative to model_dir / repo root.
case "$quant" in
  UD-Q3_K_XL)
    api_id=deepseek-v4.1-flash-1214
    default_name=deepseek-v41-1214
    first_shard=$quant/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00001-of-00008.gguf
    manifest=(
      '5782365 2592bc1df9513b5ad819e3e547e417d92217955001ac380cc2835c4517eb7be4 UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00001-of-00008.gguf'
      '48856798016 11b85bdcd8a186e6d0e51c44fea30e36a74840b897aa7c7c4a9c9ca3c1e1c140 UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00002-of-00008.gguf'
      '48089733952 6796b8f563d71ec1f7f1caf4d1fe75301fd147d4686796210eec52b87105a1f6 UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00003-of-00008.gguf'
      '49795071296 c7ba1d06fadec516e89ffe81a7345b7adb62b8f2c199f4d8b3412033c5f28a1f UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00004-of-00008.gguf'
      '49964721728 e8443f796cde5bf626ed236d8aaff99324583dc1c074c30cef2479450b32ddaa UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00005-of-00008.gguf'
      '49332670272 4bf4b07ec6e4b95baa3c5aa2e6dd90bddd0ea41057aa73bfd4e6f038d4a39b74 UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00006-of-00008.gguf'
      '36265845312 ad89b5e31196af97bf07ce89562c4b688dafd878bf11de9ac8ca60c6ac2dc51a UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00007-of-00008.gguf'
      '208902215392 49f4e08b1ec663f37c2f24bd96e6eba19c6d5da2c4c6821c5a7e87121df301cc UD-Q3_K_XL/DeepSeek-V4.1-Flash-1214-UD-Q3_K_XL-00008-of-00008.gguf'
    )
    ;;
  UD-IQ1_M)
    api_id=deepseek-v4.1-flash-1214-ud-iq1-m
    default_name=deepseek-v41-1214-ud-iq1-m
    first_shard=$quant/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf
    manifest=(
      '5782365 0043c09c0d63783321477d5fafd0193f005630fb1c57e949b491e33548cbb183 UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00001-of-00005.gguf'
      '49707334240 36bc7270971093bad1e2300ef99302121973e85c5b124c96bbc5608fa4f406eb UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00002-of-00005.gguf'
      '49292779104 630f1151db692d98b0f40d3c24c780233f741e5de2be0379454b51c57e3e3dc4 UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00003-of-00005.gguf'
      '40803169120 0d67a5048cb6c18923149553d6690c5baf0b7fa4870aaf356b88d43ffd06e751 UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00004-of-00005.gguf'
      '110595290592 64315411878314acf0910127e2c8693ad854d37517953218bf9570ac8bff5371 UD-IQ1_M/DeepSeek-V4.1-Flash-1214-UD-IQ1_M-00005-of-00005.gguf'
    )
    ;;
  *) die "Unsupported quant: $quant" ;;
esac
manifest+=(
  '972208288 22fac260c90f56b49f7395c53a039670e18c8add620fbc295419919d8aacf346 mmproj-BF16.gguf'
)

dspark=${DSPARK:-on}
case "$dspark" in
  on)
    spec=draft-dspark
    manifest+=('7976914912 adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887 dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf')
    spec_args=(--spec-type "$spec" --spec-draft-n-max 3 -md "/models/$dspark_file")
    ;;
  off)
    spec=none
    spec_args=(--spec-type "$spec")
    ;;
  *) die 'DSPARK must be on or off.' ;;
esac

ctx=${CTX:-600000}
gpu_layers=${GPU_LAYERS:-41}
tensor_split=${TENSOR_SPLIT-50,50}
moe_cache_mib=${MOE_CACHE_MIB:-0}
ubatch_size=${UBATCH_SIZE:-960}
mmproj_device=${MMPROJ_DEVICE-CUDA0}
gpus=${GPUS:-0,1}
# Tensor mode cannot use llama.cpp's GPU cache for CPU experts.
split_mode=layer
if [[ "$gpus" == *,* && "$moe_cache_mib" == 0 ]]; then
  split_mode=tensor
fi
split_mode=${SPLIT_MODE:-$split_mode}
name=${NAME:-$default_name}
bind=${BIND:-0.0.0.0}
port=${PORT:-8000}

usage() {
  local slug=${quant,,}
  cat <<EOF
Usage: deepseek-v4.1-flash-1214-${slug//_/-}.sh [--build | --prepare | --print-config]
  --build         Build the pinned Unsloth llama.cpp engine image (no weights).
  --prepare       Download + verify the $quant weights into ./models.
  --print-config  Print the effective launch settings as JSON; no Docker.
  no arguments    Start the API in a detached container (weights must be ready).

Settings: CTX=600000 GPU_LAYERS=41 GPUS=0,1 PORT=8000 BIND=0.0.0.0 NAME=$default_name
SPLIT_MODE defaults to tensor with multiple GPUs and no MoE cache, otherwise layer.
TENSOR_SPLIT sets GPU proportions (default 50,50; empty uses engine defaults).
MOE_CACHE_MIB sets the total VRAM cache for CPU experts across GPUs (default 0).
UBATCH_SIZE sets the physical prompt-processing batch size (default 960, up to 2048).
MMPROJ_DEVICE selects the vision device (default CUDA0; empty uses engine defaults).
DSPARK controls speculative decoding (on by default; off for a comparison run).
Weights are held in RAM+VRAM: --load-mode none --lazy-mode off disables
memory mapping and on-demand reads. All layers are assigned to GPUs, with
MoE weights kept in RAM. Requires the engine image (--build) and weights (--prepare).
EOF
}
[[ $# -le 1 ]] || die "$(usage)"
mode=${1:-launch}
case "$mode" in
  --help|-h) usage; exit 0 ;;
  --build) ;;
  --prepare|--print-config|launch) ;;
  *) die "$(usage)" ;;
esac

[[ "$moe_cache_mib" =~ ^(0|[1-9][0-9]{0,8})$ ]] || die 'MOE_CACHE_MIB must be a non-negative integer in MiB.'
[[ "$split_mode" == layer || "$split_mode" == tensor ]] || die 'SPLIT_MODE must be layer or tensor.'
if [[ "$split_mode" == tensor ]]; then
  [[ "$gpus" == *,* && "$moe_cache_mib" == 0 ]] || die 'Tensor mode requires multiple GPUs and MOE_CACHE_MIB=0.'
fi
[[ "$ubatch_size" =~ ^[1-9][0-9]{0,3}$ ]] && (( ubatch_size >= 32 && ubatch_size <= 2048 )) \
  || die 'UBATCH_SIZE must be in 32..2048.'

weights_bytes=0
for row in "${manifest[@]}"; do weights_bytes=$((weights_bytes + ${row%% *})); done

if [[ "$mode" == --print-config ]]; then
  exec python3 -c '
import json, sys
(repo, revision, image, model_dir, api_id, quant, first, dspark, spec, mmproj, size,
 ctx, layers, split, split_mode, moe_cache, ubatch, mmproj_device, gpus, name, bind, port) = sys.argv[1:]
print(json.dumps(dict(repo=repo, revision=revision, image=image, model_dir=model_dir,
    api_id=api_id, quant=quant, first_shard=first, dspark=dspark if spec != "none" else None, mmproj=mmproj,
    weights_bytes=int(size), context=int(ctx), gpu_layers=int(layers),
    tensor_split=split or None, split_mode=split_mode, cuda_p2p=True, moe_cache_mib=int(moe_cache), gpus=gpus,
    ubatch_size=int(ubatch), mmproj_device=mmproj_device or None,
    name=name, bind=bind, port=int(port), parallel=3, kv_unified=True,
    load_mode="none", lazy_mode="off", spec=spec, vision=True), indent=2))
' "$repo" "$revision" "$image" "$model_dir" "$api_id" "$quant" "$first_shard" \
    "$dspark_file" "$spec" "$mmproj_file" "$weights_bytes" "$ctx" "$gpu_layers" \
    "$tensor_split" "$split_mode" "$moe_cache_mib" "$ubatch_size" "$mmproj_device" "$gpus" \
    "$name" "$bind" "$port"
fi

# ---- image build (engine only; context holds just the Dockerfile) ----
if [[ "$mode" == --build ]]; then
  command -v docker >/dev/null || die 'Docker is required.'
  [[ "${DOCKER_BUILDKIT:-1}" != 0 ]] && docker buildx version >/dev/null 2>&1 \
    || die 'Enable Docker BuildKit and install Buildx for the first build.'
  export DOCKER_BUILDKIT=1
  [[ -f "$build_ctx/Dockerfile" ]] || die "Missing build context: $build_ctx/Dockerfile"
  # No --pull: reuse the local devel base; only the runtime base is fetched.
  docker build -t "$image" "$build_ctx"
  printf '[deepseek-1214] Built engine image: %s\n' "$image"
  exit 0
fi

# ---- weight prepare (download + verify into ./models) ----
missing=(); needed=0
for row in "${manifest[@]}"; do
  read -r size digest path <<< "$row"
  if [[ ! -f "$model_dir/$path" || $(stat -Lc %s -- "$model_dir/$path") != "$size" ]]; then
    missing+=("$path"); needed=$((needed + size))
  fi
done

if [[ "$mode" == --prepare ]]; then
  if (( needed > 0 )); then
    hf_cli=$(command -v hf || true)
    if [[ -z "$hf_cli" && -x "$root/.venv/bin/hf" ]]; then
      hf_cli="$root/.venv/bin/hf"
    fi
    [[ -n "$hf_cli" ]] || die 'Install the Hugging Face hf CLI first.'
    mkdir -p -- "$model_dir"
    available=$(df -B1 --output=avail -- "$model_dir" | awk 'NR==2 {print $1}')
    (( available >= needed + 1073741824 )) || die 'Insufficient free space for weights plus 1 GiB headroom.'
    HF_HUB_OFFLINE=0 HF_XET_CHUNK_CACHE_SIZE_BYTES=0 "$hf_cli" download "$repo" "${missing[@]}" \
      --revision "$revision" --local-dir "$model_dir" --max-workers 2
  fi
  for i in "${!manifest[@]}"; do
    read -r size digest path <<< "${manifest[i]}"
    file="$model_dir/$path"
    [[ -f "$file" && $(stat -Lc %s -- "$file") == "$size" ]] || die "Missing or wrong size: $path"
    printf '%s  %s\n' "$digest" "$file" | sha256sum --check --status || die "SHA-256 mismatch: $path"
  done
  printf '[deepseek-1214] Verified %s shards + sidecars: %s\n' "${#manifest[@]}" "$model_dir"
  exit 0
fi

# ---- launch ----
(( needed == 0 )) || die 'Missing or incomplete weights. Run --prepare on the host.'
docker image inspect "$image" >/dev/null 2>&1 || die 'Missing engine image. Run --build on the host.'
[[ $(docker info --format '{{.CgroupVersion}} {{.SwapLimit}}') == '2 true' ]] \
  || die 'RAM-resident launch requires Docker cgroup v2 with swap limits.'

read -r total_kib available_kib < <(awk '/^MemTotal:/ {t=$2} /^MemAvailable:/ {a=$2} END {print t,a}' /proc/meminfo)
reserve=$((24 * 1024 * 1024 * 1024))
(( available_kib * 1024 >= weights_bytes + reserve )) \
  || die "Not enough available RAM for weights plus 24 GiB headroom."
memory_bytes=$((total_kib * 1024 - reserve))

model_dir=$(realpath -e -- "$model_dir")
[[ "$model_dir" != *,* ]] || die 'MODEL_DIR must not contain commas (Docker mount syntax).'
labels=()
if [[ -n ${LLM_MANAGER_OWNER:-} ]]; then
  labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER")
fi
placement=(--cpu-moe --split-mode "$split_mode" -ngl "$gpu_layers" --moe-cache-mib "$moe_cache_mib")
if [[ "$split_mode" == tensor ]]; then
  placement+=(--flash-attn on --fit off)
fi
if [[ -n "$tensor_split" ]]; then
  placement+=(--tensor-split "$tensor_split")
fi
if [[ -n "$mmproj_device" ]]; then
  placement+=(--mmproj-device "$mmproj_device")
fi

exec docker run --detach --init --pull=never --name "$name" "${labels[@]}" \
  --gpus "\"device=$gpus\"" --memory "$memory_bytes" --memory-swap "$memory_bytes" \
  --publish "$bind:$port:8080" \
  -e GGML_CUDA_P2P=1 \
  --mount "type=bind,source=$model_dir,target=/models,readonly" \
  "$image" /usr/local/bin/llama-server \
  --model "/models/$first_shard" --alias "$api_id" \
  --host 0.0.0.0 --port 8080 \
  --mmproj "/models/$mmproj_file" \
  "${spec_args[@]}" \
  --load-mode none --lazy-mode off --override-tensor "per_layer_token_embd.weight=CPU" \
  "${placement[@]}" \
  --ctx-size "$ctx" --ubatch-size "$ubatch_size" --parallel 3 --kv-unified --jinja \
  --temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0 \
  --chat-template-kwargs '{"reasoning_effort":75}'
