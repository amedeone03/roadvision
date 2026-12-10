#!/usr/bin/env bash
# Provision a minimal RoadVision VM. REFUSES to run unless ROADVISION_AZURE_APPROVE=YES.
# Review docs/DEPLOYMENT_AZURE.md costs and security before approving.
set -euo pipefail

if [[ "${ROADVISION_AZURE_APPROVE:-}" != "YES" ]]; then
  cat <<'EOF'
Refusing to create Azure resources.

This script would create billable resources (resource group, VM, disk, NIC, public IP, NSG).
Review docs/DEPLOYMENT_AZURE.md (costs + NSG), then re-run only after explicit approval:

  ROADVISION_AZURE_APPROVE=YES ./deploy/azure/provision-vm.sh

Optional overrides:
  AZURE_LOCATION=swedencentral
  AZURE_RG=roadvision-rg
  AZURE_VM=roadvision-vm
  AZURE_VM_SIZE=Standard_B2as_v2
  AZURE_ADMIN_USER=azureuser
  AZURE_SSH_CIDR=YOUR.PUBLIC.IP.ADDRESS/32
  AZURE_DISK_SIZE_GB=64
EOF
  exit 2
fi

LOCATION="${AZURE_LOCATION:-swedencentral}"
RG="${AZURE_RG:-roadvision-rg}"
VM="${AZURE_VM:-roadvision-vm}"
SIZE="${AZURE_VM_SIZE:-Standard_B2as_v2}"
ADMIN_USER="${AZURE_ADMIN_USER:-azureuser}"
SSH_CIDR="${AZURE_SSH_CIDR:-}"
DISK_SIZE_GB="${AZURE_DISK_SIZE_GB:-64}"
IMAGE="${AZURE_IMAGE:-Canonical:ubuntu-24_04-lts:server:latest}"

if [[ -z "${SSH_CIDR}" ]]; then
  echo "Set AZURE_SSH_CIDR to your public IPv4 /32 (e.g. 203.0.113.10/32). Refusing 0.0.0.0/0."
  exit 1
fi
if [[ "${SSH_CIDR}" == "0.0.0.0/0" ]]; then
  echo "Refusing to open SSH to the entire internet. Use AZURE_SSH_CIDR=<your-ip>/32."
  exit 1
fi

if ! command -v az >/dev/null 2>&1; then
  echo "Azure CLI (az) is required."
  exit 1
fi

echo "Creating resource group ${RG} in ${LOCATION}..."
az group create --name "${RG}" --location "${LOCATION}" --output none

echo "Creating VM ${VM} size=${SIZE} (no Spot, no zone pin; this incurs charges)..."
# Do not pass --zone (avoids availability-zone pinning). Spot is off by default.
az vm create \
  --resource-group "${RG}" \
  --name "${VM}" \
  --image "${IMAGE}" \
  --size "${SIZE}" \
  --admin-username "${ADMIN_USER}" \
  --generate-ssh-keys \
  --public-ip-sku Standard \
  --nsg-rule NONE \
  --os-disk-size-gb "${DISK_SIZE_GB}" \
  --storage-sku StandardSSD_LRS \
  --output json >"/tmp/${VM}-create.json"

echo "Configuring NSG: allow SSH only from ${SSH_CIDR}; deny public HTTP/HTTPS by default..."
NSG=$(az network nsg list --resource-group "${RG}" --query "[0].name" -o tsv)
az network nsg rule create \
  --resource-group "${RG}" \
  --nsg-name "${NSG}" \
  --name AllowSshFromHome \
  --priority 1000 \
  --access Allow \
  --protocol Tcp \
  --direction Inbound \
  --source-address-prefixes "${SSH_CIDR}" \
  --destination-port-ranges 22 \
  --output none

# Explicit deny for app ports on the public IP (Compose binds to localhost anyway).
az network nsg rule create \
  --resource-group "${RG}" \
  --nsg-name "${NSG}" \
  --name DenyPublicHttp \
  --priority 1100 \
  --access Deny \
  --protocol Tcp \
  --direction Inbound \
  --source-address-prefixes '*' \
  --destination-port-ranges 80 443 8080 8000 \
  --output none || true

IP=$(az vm show --resource-group "${RG}" --name "${VM}" --show-details --query publicIps -o tsv)
echo
echo "VM created."
echo "  Resource group: ${RG}"
echo "  VM:             ${VM}"
echo "  Size:           ${SIZE}"
echo "  Location:       ${LOCATION}"
echo "  Public IP:      ${IP}"
echo "  SSH:            ssh ${ADMIN_USER}@${IP}"
echo
echo "Next: follow docs/DEPLOYMENT_AZURE.md (Docker install, .env, compose up, SSH tunnel)."
echo "Cost tip: deallocate when idle: ./deploy/azure/deallocate-vm.sh"
