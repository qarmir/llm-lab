#!/usr/bin/env bash
set -euo pipefail
launcher_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export SWIFT_QUANT=Q4_K_XL
exec bash "$launcher_dir/swift-qwen4-strata.sh" "$@"
