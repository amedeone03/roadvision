#!/usr/bin/env bash
# Read-only: list whether preferred VM sizes are available for this subscription
# in Sweden Central (only allowed student region with suitable ≥4 GiB SKUs).
# Does NOT create resources.
set -euo pipefail

LOCATION="${AZURE_LOCATION:-swedencentral}"
SIZES=(
  Standard_B2s_v2
  Standard_B2as_v2
  Standard_B2als_v2
  Standard_B2ls_v2
  Standard_D2as_v5
  Standard_B2s
  Standard_B2ms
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
  row="$(az vm list-skus \
      --location "${LOCATION}" \
      --size "${size}" \
      --all \
      --query "[?name=='${size}'] | [0].{name:name,restrictions:restrictions}" \
      -o json 2>/dev/null || true)"
  if [[ -z "${row}" || "${row}" == "null" ]]; then
    echo "MISSING  ${size} (not listed for this account/region)"
    continue
  fi
  # Empty restrictions array => deployable for this subscription in this location.
  restr_count="$(printf '%s' "${row}" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(len(d.get("restrictions") or []))' 2>/dev/null || echo "?")"
  if [[ "${restr_count}" == "0" ]]; then
    echo "OK       ${size} (no subscription restrictions)"
  else
    reasons="$(printf '%s' "${row}" | python3 -c '
import json,sys
d=json.load(sys.stdin)
print(",".join(sorted({(r.get("reasonCode") or "?") for r in (d.get("restrictions") or [])})))
' 2>/dev/null || echo "restricted")"
    echo "BLOCKED  ${size} (${reasons})"
  fi
done

echo
echo "Also check portal Create VM → Size for NotAvailableForSubscription."
echo "Verified RoadVision size: Standard_B2s_v2 in swedencentral (uses student credit; not free-tier)."
echo "Fallback to try if capacity fails: Standard_B2as_v2 (same class of cost/RAM)."
echo "Free student compute allowance (typical): B1s, B2ats_v2, B2pts_v2 — too small for this stack."
echo "This script does not create any resources."
