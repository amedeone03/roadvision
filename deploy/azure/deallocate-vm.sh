#!/usr/bin/env bash
# Stop compute billing by deallocating the VM. OS disk (and usually the public IP) still bill.
set -euo pipefail

RG="${AZURE_RG:-roadvision-rg}"
VM="${AZURE_VM:-roadvision-vm}"

if ! command -v az >/dev/null 2>&1; then
  echo "Azure CLI (az) is required."
  exit 1
fi

echo "Deallocating ${VM} in ${RG} (compute stops; disk/IP may still charge)..."
az vm deallocate --resource-group "${RG}" --name "${VM}"
echo "Done. Start later with: ./deploy/azure/start-vm.sh"
