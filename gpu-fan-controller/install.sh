#!/usr/bin/env bash
# Install the GPU 1 NVML fan-curve controller on Ubuntu.
set -Eeuo pipefail

usage() {
  cat <<'HELP'
Usage: sudo ./install.sh [--start | --enable]

  (no options) Install and validate only; do not start the service.
  --start      Start service after successful installation.
  --enable     Enable service on boot and start now.
  -h, --help   Show this message.

Run this script from the directory containing fanctl.py and
 gpu1-fan-curve.service. No changes to Wayland, Xorg or VBIOS.
HELP
}

start=0
enable=0
while (( $# > 0 )); do
  case "$1" in
    --start) start=1 ;;
    --enable) start=1; enable=1 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'Unknown option: %s\n' "$1" >&2; usage >&2; exit 2 ;;
  esac
  shift
done

if (( EUID != 0 )); then
  printf 'Please run with sudo: sudo ./install.sh\n' >&2
  exit 1
fi

src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
service='gpu1-fan-curve.service'
dest='/opt/gpu-fan-controller'
unit="/etc/systemd/system/$service"
expected_uuid='GPU-aa4fb088-d57c-2d4b-58fd-3a9a1d4dfec2'

for f in "$src/fanctl.py" "$src/$service"; do
  if [[ ! -f "$f" ]]; then
    printf 'Missing required file: %s\n' "$f" >&2
    exit 1
  fi
done
for cmd in python3 systemctl nvidia-smi install grep; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    printf 'Missing required tool: %s\n' "$cmd" >&2
    exit 1
  fi
done
if [[ ! -d /run/systemd/system ]]; then
  echo 'systemd is not running as system manager' >&2
  exit 1
fi
if ! nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -Fxq "$expected_uuid"; then
  printf 'Target GPU UUID not found: %s\n' "$expected_uuid" >&2
  exit 1
fi
if ! grep -Fq "$expected_uuid" "$src/fanctl.py"; then
  echo 'GPU UUID mismatch between installer and fanctl.py' >&2
  exit 1
fi
python3 - "$src/fanctl.py" <<'PY'
import ast, ctypes, sys
ast.parse(open(sys.argv[1], encoding='utf-8').read(), filename=sys.argv[1])
lib = ctypes.CDLL('libnvidia-ml.so.1')
for name in ('nvmlInit_v2', 'nvmlDeviceGetHandleByUUID', 'nvmlDeviceGetNumFans',
             'nvmlDeviceGetTemperature', 'nvmlDeviceGetFanSpeed_v2',
             'nvmlDeviceSetFanSpeed_v2', 'nvmlDeviceSetDefaultFanSpeed_v2'):
    getattr(lib, name)
print('Python syntax and required NVML symbols: OK')
PY

# Stop the old instance (if any), restoring automatic fan operation.
if systemctl is-active --quiet "$service"; then
  echo "Stopping existing $service ..."
  systemctl stop "$service"
fi

install -d -m 0755 "$dest"
install -m 0755 "$src/fanctl.py" "$dest/fanctl.py"
install -m 0644 "$src/$service" "$unit"
systemctl daemon-reload

echo 'Checking GPU temperature and fan sensors (read-only):'
python3 "$dest/fanctl.py" status

if (( enable )); then
  systemctl enable --now "$service"
elif (( start )); then
  systemctl start "$service"
fi

printf '\nInstallation complete.\n'
if (( start )); then
  systemctl --no-pager --full status "$service" || true
else
  printf 'Service not started. Start with: sudo systemctl start %s\n' "$service"
fi
printf 'Logs: journalctl -u %s -f\n' "$service"
printf 'Stop: sudo systemctl stop %s\n' "$service"
