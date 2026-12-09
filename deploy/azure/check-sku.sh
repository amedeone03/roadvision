#!/usr/bin/env bash
# Read-only: list whether preferred VM sizes are available for this subscription
# in North Europe. Does NOT create resources.
set -euo pipefail

LOCATION="${AZURE_LOCATION:-northeurope}"
SIZES=(
  Standard_B2s
  Standard_B2ms
  Standard_B2s_v2
  Standard_B1s
  Standard_B2ats_v2
  Standard_B2pts_v2
)

if ! command -v az >/dev/null 2>&1; then
  echo "Azure CLI (az) is not installed. Install from https://learn.microsoft.com/cli/azure/install-azure-cli"
  echo "Then: az login"
  exit 1
fi

echo "Subscription:"
az account show --query "{name:name,id:id,state:state}" -o table
echo
echo "Checking VM size availability in ${LOCATION} (read-only)..."
echo

for size in "${SIZES[@]}"; do
  # Suppress errors for missing SKUs; print a compact status line.
  if az vm list-skus \
      --location "${LOCATION}" \
      --size "${size}" \
      --all \
      --query "[?name=='${size}'].{name:name,restricted:restrictions}" \
      -o tsv 2>/dev/null | grep -q .; then
    echo "PRESENT  ${size}"
  else
    echo "MISSING  ${size} (not listed or not available for this account/region)"
  fi
done

echo
echo "Also check portal Create VM → Size for NotAvailableForSubscription."
echo "Free student compute allowance (typical): B1s, B2ats_v2, B2pts_v2 — not Standard_B2s."
echo "This script does not create any resources."
