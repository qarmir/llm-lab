#!/usr/bin/env bash
set -euo pipefail
launcher_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec bash "$launcher_dir/deepseek-v4.1-flash-1214-maya-common.sh" UD-Q2_K_XL "$@"
