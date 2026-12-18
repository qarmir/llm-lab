#!/usr/bin/env bash
set -euo pipefail
LAB_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
ROOT="${ROOT:-$LAB_ROOT/models/swift-qwen4-strata}"
BIND="${BIND:-0.0.0.0}"
PORT="${PORT:-8000}"
CTX="${CTX:-655360}"
GPUS="${GPUS:-0,1}"
KV="${KV:-int8}"
CHUNK="${CHUNK:-4096}"
DRAFT="${DRAFT:-dflash2}"
EFFORT="${EFFORT:-xhigh}"
SPEC="${SPEC:-2}"
DRAFT_CAP="${DRAFT_CAP:-}"
parallel=3

ENGINE_REV=ab483d06eab83801b239c427a473a5d9dbd02dab
IMAGE="strata-sm86:${ENGINE_REV:0:12}"
if [[ ${1:-} == --build ]]; then
  exec bash "$LAB_ROOT/launchers/docker/qwen4-strata.sh" --build
fi

MODEL_REPO='ukisai/Swift-Qwen4-35B-A3B-GGUF'
MODEL_REV=660ec6cb76afef682697c24d03c331ee2d9c0d05
PLE='engram/Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file'
PLE_SHA256=419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
AUX_REPO='alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF'
AUX_REV=59f77ab10d7e4ff89294806b0c9d2ca3ab705487
PROFILE='expert-profile-40x256.bin'
DRAFTER='dflash2-q4_0-sel4.pack'
RUNTIME="runtime/$ENGINE_REV/$MODEL_REV"
case "${SWIFT_QUANT:-GSQ-RCO-IQ3_S}" in
  GSQ-RCO-IQ3_S)
    default_name=swift-qwen4-strata
    MODEL_ID='Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S'
    GGUF="$MODEL_ID.gguf"
    GGUF_SHA256=a3e5049256829ec319faff0ac099305a731f121797f21d431438432c1f8f84fd
    ;;
  Q4_K_M|Q4_K_XL)
    if [[ "$SWIFT_QUANT" == Q4_K_M ]]; then
      default_name=swift-qwen4-strata-q4-k-m
      GGUF_SHA256=0ff258f1acaa79f95d713c1e2b9fdb20bbe8d149ec5928cb4d30a5882916961a
      parallel=1
    else
      default_name=swift-qwen4-strata-q4-k-xl
      GGUF_SHA256=c0b1a1570b8bb9bc44d91f6b7782e509ca9dedd73da0858c1530a78b507df712
    fi
    MODEL_ID="Swift-Qwen4-35B-A3B-$SWIFT_QUANT"
    # Shard 2 is byte-identical to $PLE. The converter reads only shard 1;
    # the engine opens the shared table explicitly through --ple-gguf.
    GGUF="$SWIFT_QUANT/$MODEL_ID-00001-of-00002.gguf"
    RUNTIME+="/$SWIFT_QUANT"
    ;;
  Q5_K_XL)
    default_name=swift-qwen4-strata-q5-k-xl
    MODEL_ID="Swift-Qwen4-35B-A3B-$SWIFT_QUANT"
    GGUF_SHA256=11ca43e5dde00db9f9249f20ccf2215b2781161c6487a26d7352c0f9c01bd1f4
    # Shard 2 is byte-identical to $PLE (same LFS blob). The converter reads
    # only shard 1; the engine opens the shared table via --ple-gguf.
    PLE='engram/Swift-Qwen4-35B-A3B-engram-Q5_1.gguf_file'
    PLE_SHA256=936673997e4764f046df6db5b59875c26b2b7cd0dfeb4e369458b02bb9c2f25e
    GGUF="$SWIFT_QUANT/$MODEL_ID-00001-of-00002.gguf"
    RUNTIME+="/$SWIFT_QUANT"
    ;;
  *) echo 'SWIFT_QUANT must be GSQ-RCO-IQ3_S, Q4_K_M, Q4_K_XL or Q5_K_XL' >&2; exit 2 ;;
esac
NAME="${NAME:-$default_name}"
export HF_HUB_DISABLE_TELEMETRY=1 HF_XET_TELEMETRY_ENABLED=0 DO_NOT_TRACK=1

usage() { echo "Usage: $default_name.sh [--build | --prepare | --print-config]"; }
case "${1:-launch}" in
  -h|--help) usage; exit 0 ;;
  launch|--prepare|--print-config) ;;
  *) usage >&2; exit 2 ;;
esac
case "$DRAFT" in dflash2|off) ;; *) echo 'DRAFT must be dflash2 or off' >&2; exit 2 ;; esac
case "$EFFORT" in off|low|high|xhigh) ;; *) echo 'Unsupported EFFORT' >&2; exit 2 ;; esac
[[ "$SPEC" =~ ^[0-9]+$ ]] && (( SPEC >= 1 && SPEC <= 16 )) || { echo 'Invalid SPEC' >&2; exit 2; }
[[ -z "$DRAFT_CAP" || ( "$DRAFT_CAP" =~ ^[0-9]+$ && DRAFT_CAP -ge 1 && DRAFT_CAP -le 16 ) ]] || { echo 'Invalid DRAFT_CAP' >&2; exit 2; }
[[ "$CTX" =~ ^[1-9][0-9]{0,6}$ ]] && (( CTX <= 1048576 )) || { echo 'Invalid CTX' >&2; exit 2; }
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo 'Invalid GPUS' >&2; exit 2; }

config() {
  python3 - "$RUNTIME" "$MODEL_ID" "$PLE" "$PROFILE" "$DRAFTER" "$CTX" "$GPUS" "$KV" "$CHUNK" "$DRAFT" "$EFFORT" "$SPEC" "$DRAFT_CAP" "$parallel" <<'PY'
import json, sys
from pathlib import Path
runtime, model, ple, profile, drafter, ctx, gpus, kv, chunk, draft, effort, spec, draft_cap, parallel = sys.argv[1:]
root = Path('/models')
p = root / runtime
args = ['--pack', str(p/'pack'), '--native', str(p/'trunk.gguf'), '--native-dense-gguf', str(p/'trunk.gguf'),
        '--ple-gguf', str(root/ple), '--expert-profile', str(root/profile), '--expert-cache', 'auto',
        '--prefill', chunk, '--max-context', ctx, '--kv', kv, '--vram-reserve-mib', '1024', '--spec', spec]
if draft_cap:
    args += ['--draft-cap', draft_cap]
if draft == 'dflash2':
    args += ['--draft', 'dflash2', '--draft-model', str(root/drafter), '--draft-fallback', 'none']
env = {'STRATA_NO_ARENA_THP': '1', 'STRATA_GDN_SPLIT': '16', 'STRATA_MOE_SH9': '0'}
if model.endswith('-Q4_K_M'):
    env['STRATA_P2P_HANDOFF'] = '1'
print(json.dumps({'exe': '/opt/strata/build/strata', 'cwd': '/opt/strata', 'model_name': model,
                  'arch': 'qwen4exp_q4_lite', 'geometry': 'q4_lite', 'backend': 'cuda',
                  'tokenizer': str(p/'tokenizer'), 'args': args, 'gpu': list(range(len(gpus.split(',')))),
                  'layer_split': 'auto', 'parallel': int(parallel), 'drafting': draft, 'reasoning_effort': effort,
                  'reasoning_close_retry': True, 'open_browser': False,
                  'allowed_hosts': ['llm-server.lan', 'localhost', '127.0.0.1'],
                  'log': '/tmp/strata-engine.log',
                  'env': env}))
PY
}

if [[ ${1:-} == --print-config ]]; then
  config
  exit 0
fi
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Missing $IMAGE; run $default_name.sh --build first." >&2
  exit 1
fi

prepared=("$RUNTIME/trunk.gguf" "$RUNTIME/pack/index.txt" "$RUNTIME/pack/dense.bin"
          "$RUNTIME/pack/native_experts.txt" "$RUNTIME/tokenizer/vocab.json")
assets=("$PLE" "$PROFILE")
[[ "$DRAFT" != dflash2 ]] || assets+=("$DRAFTER")
if [[ ${1:-} == --prepare ]]; then
  mkdir -p -- "$ROOT/$RUNTIME"
  ROOT=$(realpath -e -- "$ROOT")
  hf download "$MODEL_REPO" "$GGUF" "$PLE" --revision "$MODEL_REV" --local-dir "$ROOT"
  hf download "$AUX_REPO" "${assets[@]:1}" --revision "$AUX_REV" --local-dir "$ROOT"
  (
    cd -- "$ROOT"
    printf '%s  %s\n' \
      "$GGUF_SHA256" "$GGUF" \
      "$PLE_SHA256" "$PLE" \
      b4b6390adf9b89a3f81683632b1d36ad6cce1390d49ba7457a95f330b024ee36 "$PROFILE" | sha256sum -c -
    if [[ "$DRAFT" == dflash2 ]]; then
      printf '%s  %s\n' 5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b "$DRAFTER" | sha256sum -c -
    fi
  )
  rebuild=0
  for file in "${prepared[@]}"; do
    [[ -s "$ROOT/$file" ]] || rebuild=1
  done
  if (( rebuild )) || [[ ! -f "$ROOT/$RUNTIME/.prepared" ]]; then
    rm -f -- "$ROOT/$RUNTIME/.prepared"
    docker run --rm --network none --user "$(id -u):$(id -g)" -v "$ROOT:/models" "$IMAGE" bash -euc '
      python terminal/tools/qwen4_split_gguf.py --gguf "$1" --out "$2/trunk.gguf"
      python terminal/tools/iq_pack.py --gguf "$2/trunk.gguf" --out "$2/pack" --compat-bf16
      tool=$(find /opt/strata -name strata_tokenizer.py -type f -print -quit)
      python "$tool" --gguf "$2/trunk.gguf" --out "$2"
    ' bash "/models/$GGUF" "/models/$RUNTIME"
    for file in "${prepared[@]}"; do
      [[ -s "$ROOT/$file" ]] || { echo "Conversion did not produce $ROOT/$file." >&2; exit 1; }
    done
    touch "$ROOT/$RUNTIME/.prepared"
  fi
  exit 0
fi

ROOT=$(realpath -e -- "$ROOT")
for file in "${prepared[@]}" "${assets[@]}"; do
  [[ -s "$ROOT/$file" ]] || { echo "Missing $ROOT/$file; run --prepare first." >&2; exit 1; }
done
[[ -f "$ROOT/$RUNTIME/.prepared" ]] || { echo 'Run --prepare first.' >&2; exit 1; }
labels=()
if [[ -n "${LLM_MANAGER_OWNER:-}" ]]; then labels+=(--label "llm.lab.manager.owner=$LLM_MANAGER_OWNER"); fi
launch_config=$(config)
exec docker run --detach --init --pull=never \
  --name "$NAME" "${labels[@]}" -p "$BIND:$PORT:8000" \
  --gpus "\"device=$GPUS\"" --ipc=host -v "$ROOT:/models:ro" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID -e HF_HUB_OFFLINE=1 -e HF_HUB_DISABLE_TELEMETRY=1 -e DO_NOT_TRACK=1 \
  -e "STRATA_LAUNCH_CONFIG=$launch_config" "$IMAGE" /bin/sh -ec '
    printf "%s\n" "$STRATA_LAUNCH_CONFIG" > /tmp/strata-launch.json
    unset STRATA_LAUNCH_CONFIG
    exec "$@"
  ' strata-launch python terminal/serve/server.py \
  --engine strata --config /tmp/strata-launch.json --host 0.0.0.0 --port 8000
