#!/usr/bin/env bash
# Start a previously deallocated RoadVision VM.
set -euo pipefail

RG="${AZURE_RG:-roadvision-rg}"
VM="${AZURE_VM:-roadvision-vm}"

if ! command -v az >/dev/null 2>&1; then
  echo "Azure CLI (az) is required."
  exit 1
fi

echo "Starting ${VM} in ${RG}..."
az vm start --resource-group "${RG}" --name "${VM}"
IP=$(az vm show --resource-group "${RG}" --name "${VM}" --show-details --query publicIps -o tsv)
echo "Public IP: ${IP}"
echo "SSH: ssh azureuser@${IP}"
