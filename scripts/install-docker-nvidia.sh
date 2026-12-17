#!/usr/bin/env bash
set -euo pipefail

ubuntu_packages=(
  docker.io=29.1.3-0ubuntu3~24.04.2
  docker-compose-v2=2.40.3+ds1-0ubuntu1~24.04.1
  docker-buildx=0.30.1-0ubuntu1~24.04.1
  containerd=2.2.1-0ubuntu1~24.04.4
  runc=1.3.4-0ubuntu1~24.04.1
)
toolkit_version=1.20.2-1
nvidia_packages=(
  "nvidia-container-toolkit=$toolkit_version"
  "nvidia-container-toolkit-base=$toolkit_version"
  "libnvidia-container-tools=$toolkit_version"
  "libnvidia-container1=$toolkit_version"
)
nvidia_repo=https://nvidia.github.io/libnvidia-container
keyring=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
source_file=/etc/apt/sources.list.d/nvidia-container-toolkit.list
source_line="deb [signed-by=$keyring] $nvidia_repo/stable/deb/\$(ARCH) /"

usage() {
  printf '%s\n' \
    'Usage: sudo bash scripts/install-docker-nvidia.sh' \
    '       bash scripts/install-docker-nvidia.sh --print-config' \
    'Install the LLM Lab Docker stack on Ubuntu 24.04 amd64.' \
    'Requires the Ubuntu noble-updates archive with main and universe enabled.'
}

die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

case "${1:-}" in
  --print-config)
    printf '%s\n' 'Ubuntu 24.04 amd64 (noble; main and universe):' "${ubuntu_packages[@]}"
    printf '\n%s\n' "$source_line"
    printf '%s\n' "${nvidia_packages[@]}"
    exit 0
    ;;
  -h|--help) usage; exit 0 ;;
  '') ;;
  *) usage >&2; exit 2 ;;
esac

(( EUID == 0 )) || die 'Run this script with sudo.'
source /etc/os-release
[[ "$ID" == ubuntu && "$VERSION_ID" == 24.04 && "$(dpkg --print-architecture)" == amd64 ]] \
  || die 'Expected Ubuntu 24.04 amd64.'

# Use the local daemon even if Docker points at another host in this shell.
docker_local=(docker --host unix:///var/run/docker.sock)
unset DOCKER_CONTEXT
if systemctl is-active --quiet docker.service; then
  running_containers=$("${docker_local[@]}" ps --quiet)
  [[ -z "$running_containers" ]] || die 'Docker has running containers. Run during a maintenance window.'
fi

if [[ -e "$source_file" ]] && ! grep -Fxq "$source_line" "$source_file"; then
  die "Existing $source_file differs from the expected NVIDIA stable source. Review it before installing."
fi

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=l
apt-get -o APT::Update::Error-Mode=any update
apt-get install -y --no-remove ca-certificates curl gnupg

tmp_dir=$(mktemp -d)
trap 'rm -r -- "$tmp_dir"' EXIT
curl --fail --silent --show-error --location "$nvidia_repo/gpgkey" --output "$tmp_dir/nvidia.asc"
gpg --batch --yes --dearmor --output "$tmp_dir/nvidia.gpg" "$tmp_dir/nvidia.asc"
install -m 0644 "$tmp_dir/nvidia.gpg" "$keyring"
if [[ ! -e "$source_file" ]]; then
  printf '%s\n' "$source_line" > "$source_file"
fi

apt-get -o APT::Update::Error-Mode=any update
packages=("${ubuntu_packages[@]}" "${nvidia_packages[@]}")
apt-get install -y --no-remove "${packages[@]}"

mkdir -p /etc/docker
nvidia-ctk runtime configure --runtime=docker
dockerd --validate --config-file=/etc/docker/daemon.json
systemctl enable --now containerd.service docker.service
systemctl reload docker.service

for attempt in {1..10}; do
  if [[ "$("${docker_local[@]}" info --format '{{if index .Runtimes "nvidia"}}ready{{end}}')" == ready ]]; then
    break
  fi
  (( attempt < 10 )) || die 'The local Docker daemon did not register the nvidia runtime.'
  sleep 1
done

dpkg-query -W -f='${Package} ${Version}\n' "${packages[@]%=*}"
"${docker_local[@]}" version
"${docker_local[@]}" compose version
"${docker_local[@]}" buildx version
nvidia-ctk --version
