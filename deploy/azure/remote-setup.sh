#!/usr/bin/env bash
# Run ON the Azure VM after Docker is installed.
# Clones (or updates) the repo, prepares .env from the Azure example, and builds the stack.
# Does not open public HTTP ports. Access via SSH tunnel by default.
set -euo pipefail

REPO_URL="${ROADVISION_REPO_URL:-https://github.com/amedeone03/roadvision.git}"
APP_DIR="${ROADVISION_APP_DIR:-${HOME}/roadvision}"
BRANCH="${ROADVISION_BRANCH:-main}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker not found. Run deploy/azure/install-docker-on-vm.sh first."
  exit 1
fi

if [[ ! -d "${APP_DIR}/.git" ]]; then
  git clone --branch "${BRANCH}" "${REPO_URL}" "${APP_DIR}"
else
  git -C "${APP_DIR}" fetch origin
  git -C "${APP_DIR}" checkout "${BRANCH}"
  git -C "${APP_DIR}" pull --ff-only origin "${BRANCH}"
fi

cd "${APP_DIR}"

if [[ ! -f .env ]]; then
  cp .env.azure.example .env
  echo "Created .env from .env.azure.example."
  echo "EDIT .env now: set ROADVISION_ADMIN_PASSWORD_HASH and ROADVISION_SESSION_SECRET."
  echo "Generate hash: docker run --rm -it python:3.12-slim bash -lc 'pip -q install argon2-cffi && python -c \"...\"'"
  echo "Or install a venv and run: python -m backend.hash_password"
  echo "Then re-run this script."
  exit 3
fi

# Add a small swap file if RAM is tight (idempotent).
if [[ ! -f /swapfile ]] && [[ "$(id -u)" -ne 0 ]]; then
  if command -v sudo >/dev/null 2>&1; then
    TOTAL_KB=$(awk '/MemTotal/ {print $2}' /proc/meminfo)
    if (( TOTAL_KB < 5500000 )); then
      echo "Creating 2G /swapfile for 4 GiB-class VMs..."
      sudo fallocate -l 2G /swapfile
      sudo chmod 600 /swapfile
      sudo mkswap /swapfile
      sudo swapon /swapfile
      if ! grep -q '^/swapfile ' /etc/fstab; then
        echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab >/dev/null
      fi
    fi
  fi
fi

docker compose -f docker-compose.yml -f docker-compose.azure.yml up -d --build

echo
echo "Stack starting. Check:"
echo "  docker compose -f docker-compose.yml -f docker-compose.azure.yml ps"
echo "  curl -fsS http://127.0.0.1:8080/health"
echo
echo "From your laptop (tunnel):"
echo "  ssh -L 8080:127.0.0.1:8080 azureuser@VM_PUBLIC_IP"
echo "  open http://127.0.0.1:8080"
