#!/usr/bin/env bash
# Combined installer: NVIDIA GPU fan controller + Docker/NVIDIA container stack.
# Delegates to gpu-fan-controller/install.sh and scripts/install-docker-nvidia.sh.
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fan_installer="$root/gpu-fan-controller/install.sh"
docker_installer="$root/scripts/install-docker-nvidia.sh"

usage() {
  cat <<'HELP'
Usage: sudo bash install.sh [options]

Installs, in order:
  1. gpu-fan-controller/  NVML fan curve service for all NVIDIA GPUs
  2. scripts/install-docker-nvidia.sh
     Docker Engine/Compose/Buildx + NVIDIA Container Toolkit (pinned
     Ubuntu 24.04 versions)

Options:
  --start        Start the fan service after installation (default: not started).
  --enable       Enable the fan service on boot and start now.
  --skip-fan     Install the Docker stack only.
  --skip-docker  Install the fan controller only.
  -h, --help     Show this message.

The Docker step needs a maintenance window: it refuses to run while the
local Docker daemon has running containers.
HELP
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

do_fan=1
do_docker=1
fan_args=()
while (( $# > 0 )); do
  case "$1" in
    --start|--enable) fan_args+=("$1") ;;
    --skip-fan) do_fan=0 ;;
    --skip-docker) do_docker=0 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
(( do_fan || do_docker )) || die 'Nothing to install.'

(( EUID == 0 )) || die 'Run this script with sudo.'
for f in "$fan_installer" "$docker_installer"; do
  [[ -r "$f" ]] || die "Missing installer: $f"
done

# Fail fast before installing the fan controller if the Docker step cannot run.
if (( do_docker )) && systemctl is-active --quiet docker.service; then
  running="$(docker --host unix:///var/run/docker.sock ps --quiet)"
  [[ -z "$running" ]] || die 'Docker has running containers; the Docker step needs a maintenance window (or use --skip-docker).'
fi

if (( do_fan )); then
  bash "$fan_installer" ${fan_args[@]+"${fan_args[@]}"}
fi
if (( do_docker )); then
  bash "$docker_installer"
fi

printf '\nAll requested components installed.\n'
