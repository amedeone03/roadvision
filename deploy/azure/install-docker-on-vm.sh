#!/usr/bin/env bash
# Run ON the Ubuntu 24.04 VM after SSH login. Installs Docker Engine + Compose plugin.
# Does not clone the app or start containers.
set -euo pipefail

if [[ "$(id -u)" -eq 0 ]]; then
  echo "Run as a normal sudo user, not root."
  exit 1
fi

sudo apt-get update
sudo apt-get install -y ca-certificates curl gnupg

sudo install -m 0755 -d /etc/apt/keyrings
if [[ ! -f /etc/apt/keyrings/docker.asc ]]; then
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo tee /etc/apt/keyrings/docker.asc >/dev/null
  sudo chmod a+r /etc/apt/keyrings/docker.asc
fi

ARCH="$(dpkg --print-architecture)"
CODENAME="$(. /etc/os-release && echo "${VERSION_CODENAME}")"
echo "deb [arch=${ARCH} signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin

sudo usermod -aG docker "${USER}"
echo "Docker installed. Log out and back in (or: newgrp docker), then:"
echo "  docker compose version"
echo "  docker run --rm hello-world"
