#!/usr/bin/env bash
# Delete the entire resource group (VM, disks, NICs, public IPs, NSGs).
# Requires ROADVISION_AZURE_APPROVE=YES. Irreversible for data on those disks.
set -euo pipefail

if [[ "${ROADVISION_AZURE_APPROVE:-}" != "YES" ]]; then
  cat <<'EOF'
Refusing to delete Azure resources.

This deletes the whole resource group and stops related charges (after Azure finishes deletion).
Data on the VM OS disk and any attached disks is lost.

  ROADVISION_AZURE_APPROVE=YES ./deploy/azure/cleanup.sh
EOF
  exit 2
fi

RG="${AZURE_RG:-roadvision-rg}"

if ! command -v az >/dev/null 2>&1; then
  echo "Azure CLI (az) is required."
  exit 1
fi

echo "Deleting resource group ${RG}..."
az group delete --name "${RG}" --yes --no-wait
echo "Delete requested. Confirm in the portal that no leftover roadvision resources remain."
