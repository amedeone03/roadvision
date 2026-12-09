# RoadVision — Azure deployment guide (Milestone 9)

This guide prepares a **secure, low-cost** deployment of the existing Docker Compose stack on a single Microsoft Azure Linux VM. It does **not** redesign the application, introduce Kubernetes, or add paid managed services (AKS, App Service, ACR, managed databases).

**Status:** documentation and scripts are ready. Azure resources must **not** be created until you review costs and security and explicitly approve provisioning.

Related files:

| Path | Role |
|---|---|
| `docker-compose.yml` | Local/base Compose stack (unchanged behaviour) |
| `docker-compose.azure.yml` | Remote overlay: memory/CPU limits, `MAX_ACTIVE_JOBS=1` |
| `.env.azure.example` | Production-oriented env template |
| `deploy/azure/*.sh` | SKU check, gated provision, start/stop, cleanup, Docker install |
| `deploy/azure/Caddyfile.example` | Optional HTTPS reverse proxy |

---

## 1. Architecture

```
Laptop ──SSH (port 22, your IP only)──► Azure VM (Ubuntu 24.04 x64)
                                         │
                                         ├─ Docker Compose
                                         │    frontend (Nginx) ──127.0.0.1:8080
                                         │    api (FastAPI)    ──internal only
                                         │    worker (YOLO CPU)──internal only
                                         │
                                         └─ Named volumes: uploads, api (SQLite),
                                            jobs, models

Optional later:
  Browser ──HTTPS──► Caddy (host) ──► 127.0.0.1:8080
```

- **Reuse** the three-container Compose architecture from Milestone 7–8.
- Frontend remains bound to **127.0.0.1**. API and worker publish **no** host ports.
- **Safe default access:** SSH local port forward (no public HTTP/HTTPS).
- **Public access:** only after a real hostname + Caddy TLS + `ROADVISION_SECURE_COOKIES=true`.

---

## 2. Azure for Students — eligibility and free VMs

Azure for Students typically includes:

- **$100 credit** usable within 12 months (your subscription).
- Monthly free amounts of selected services for eligible accounts, including up to **750 hours** of certain B-series VMs: commonly **`Standard_B1s`**, **`Standard_B2ats_v2`**, **`Standard_B2pts_v2`**.

Important:

| SKU | Approx. RAM | In student free VM list? | Viable for RoadVision? |
|---|---:|---|---|
| `Standard_B1s` | 1 GiB | Yes (typical) | **No** — far too small |
| `Standard_B2ats_v2` | 1 GiB | Yes (typical) | **No** — far too small |
| `Standard_B2pts_v2` | ~1 GiB (ARM) | Yes (typical) | **No** for this stack as documented (RAM + prefer x64) |
| `Standard_B2s` | 4 GiB | **No** | **Minimum candidate** — **uses credit** |
| `Standard_B2ms` / `B2s_v2` | 8 GiB | **No** | Safer RAM — roughly **2×** B2s compute cost |

**Do not assume `Standard_B2s` is free.** It is **not** on the usual student free VM list. Running it consumes your **$100 credit**. Availability can still return `NotAvailableForSubscription` by region/quota — check before create.

Offers change; confirm in the portal: **Azure for Students → Free services** and the Create VM size picker.

---

## 3. Recommended VM and cost estimates

### Recommendation (lowest viable for occasional demos)

| Item | Choice | Why |
|---|---|---|
| Region | North Europe | Matches your preference |
| OS | Ubuntu Server 24.04 LTS x64 | Matches scripts |
| Size | **`Standard_B2s` (2 vCPU, 4 GiB)** | Cheapest SKU that can *possibly* run all three containers + CPU YOLO for short clips |
| OS disk | **64 GiB Standard SSD (E6-class)** | Avoids large Premium defaults; images + Docker layers + volumes need space |
| Public IP | Standard SKU | Required for SSH; keep NSG locked |
| Access | SSH tunnel first | No public app ports |

**4 GiB is tight.** Expect:

- Need a **2 GiB swap** file (scripted in `remote-setup.sh`).
- Compose memory caps in `docker-compose.azure.yml`.
- `ROADVISION_MAX_ACTIVE_JOBS=1`.
- Short test videos only; long 1080p jobs may OOM or thrash.

If demos fail under memory pressure, step up to **`Standard_B2ms` (8 GiB)** — safer, roughly double compute cost.

### Approximate retail costs (North Europe, Linux, USD, ~2026 list prices)

Assumptions: 730 hours ≈ 1 month. **Excludes tax.** Confirm in Azure Pricing Calculator / Cost Analysis for your subscription.

| Resource | Unit estimate | 24/7 month | Demo-only note |
|---|---:|---:|---|
| `Standard_B2s` compute | ~$0.045 / hour (~$33 / mo) | ~$33 | **$0 when deallocated** |
| `Standard_B2ms` compute | ~$0.091 / hour (~$66 / mo) | ~$66 | **$0 when deallocated** |
| 64 GiB Standard SSD OS disk | ~$5–10 / mo (region/tier dependent) | ~$5–10 | **Still bills while deallocated** |
| Standard public IPv4 | ~$3–4 / mo if kept allocated | ~$3–4 | Often **still bills** when VM is deallocated |
| Egress | first ~100 GB/mo often free (general Azure); student offers may quote lower free egress — verify | variable | Keep demos small |

**Illustrative totals (B2s + disk + public IP):**

| Pattern | Rough monthly |
|---|---:|
| VM **running 24/7** | ~$40–50 (compute + disk + IP) |
| VM **deallocated**, disk+IP kept | ~$8–15 |
| **10 demo hours** / month + disk+IP | ~$8–15 + ~$0.45 compute |

With **$100** credit, 24/7 B2s can exhaust the budget in roughly **2–2.5 months**. Prefer **deallocate between demos**.

Previously unavailable **`Standard_D2s_v3` (~$78/mo)** is a poor fit for this budget.

### B-series CPU credits

B-series VMs are **burstable**. After sustained full-CPU work (YOLO + FFmpeg), **CPU credits deplete** and the VM throttles to a low baseline. Expect:

- First minutes may be fine; long jobs slow dramatically.
- Prefer short clips for demos; deallocate/idle to rebuild credits when the SKU allows.

---

## 4. Security settings (least privilege)

| Control | Setting |
|---|---|
| SSH | Allow **only** your public IPv4 `/32` in the NSG. **Never** `0.0.0.0/0` unless you consciously accept the risk |
| App ports | **Deny** public 80/443/8080/8000 at the NSG for the tunnel-first setup |
| Compose publish | Frontend `127.0.0.1:8080` only; API/worker unexposed |
| Auth | Existing single-admin Argon2id + SQLite sessions + CSRF |
| Secrets | Only in VM `.env` via Compose `env_file` (no `${HASH}` remapping) |
| Cookies | `ROADVISION_SECURE_COOKIES=false` for SSH-tunnel HTTP localhost; `true` only behind real HTTPS |
| CSRF origins | Must match the browser origin you actually use |
| Docs | `ROADVISION_ENABLE_DOCS=false` |
| Spot VMs | **Not used** unless you explicitly approve |

**Do not** put an HTTP-only authenticated UI on a public IP.

---

## 5. Step-by-step provisioning (after your approval)

### 0. Prerequisites on your laptop

1. Install [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) (`az` is not required inside the repo to prepare files; it **is** required to provision).
2. `az login` with the Azure for Students account.
3. Note your public IPv4 (for NSG): e.g. visit a “what is my IP” service.

### 1. Read-only SKU check (no charges)

```bash
chmod +x deploy/azure/*.sh
./deploy/azure/check-sku.sh
```

Confirm `Standard_B2s` is present and not subscription-restricted in North Europe. If missing, try another region **only** after re-estimating cost, or consider `Standard_B2ms`.

### 2. Portal alternative (same resources)

If you prefer the portal:

1. Create resource group `roadvision-rg` in **North Europe**.
2. Create VM `roadvision-vm`:
   - Image: Ubuntu Server 24.04 LTS
   - Size: `Standard_B2s` (or approved alternative)
   - Authentication: **SSH public key**
   - OS disk: 64 GiB **Standard SSD**
   - Public IP: Standard
3. Networking → NSG inbound:
   - Allow TCP 22 from `YOUR_IP/32`
   - Do **not** allow 80/443/8080 for the tunnel-first setup
4. Review the portal cost estimate before **Create**.

### 3. CLI provision (gated)

The script **refuses** to run without approval:

```bash
# Dry refusal (safe):
./deploy/azure/provision-vm.sh

# Only after you explicitly approve the plan in chat / review:
ROADVISION_AZURE_APPROVE=YES \
  AZURE_SSH_CIDR='YOUR.PUBLIC.IP/32' \
  AZURE_VM_SIZE=Standard_B2s \
  ./deploy/azure/provision-vm.sh
```

### 4. Cost Management budget alerts

Budget alerts are **notifications**, not a hard cap.

Portal: **Cost Management + Billing → Budgets → Add**

Suggested thresholds on the student subscription / `roadvision-rg`:

| Alert | % of budget | Example if budget = $40 |
|---|---:|---|
| Early warning | 50% | $20 |
| Action soon | 75% | $30 |
| Stop demos | 90% | $36 |

Also enable the subscription spending limit behaviour if available for Students (when credit is exhausted, resources stop rather than charging a card — confirm in your offer terms).

---

## 5. Docker installation on the VM

```bash
ssh azureuser@VM_PUBLIC_IP
# copy or curl the script, or clone the repo first
bash deploy/azure/install-docker-on-vm.sh
# log out / newgrp docker
```

Verify: `docker compose version` and `docker run --rm hello-world`.

Build **on the VM** (native **linux/amd64**). Do not assume success from local Apple Silicon `linux/aarch64` images.

---

## 6. Environment variables

On the VM:

```bash
cp .env.azure.example .env
# Edit secrets — generate a fresh admin password hash and session secret.
# Prefer single-quoted Argon2id hashes. Do NOT use $$.
```

Validate without printing secrets (from a checkout with Python deps, or inside the API image after build):

```bash
set -a && source .env && set +a
python -m backend.check_auth_config
```

Tunnel-first trusted origins:

```bash
ROADVISION_SECURE_COOKIES=false
ROADVISION_TRUSTED_ORIGINS=http://127.0.0.1:8080,http://localhost:8080
```

---

## 7. Deploy the stack

```bash
cd ~/roadvision
bash deploy/azure/remote-setup.sh
# or:
docker compose -f docker-compose.yml -f docker-compose.azure.yml up -d --build
```

From your laptop:

```bash
ssh -L 8080:127.0.0.1:8080 azureuser@VM_PUBLIC_IP
# Browser: http://127.0.0.1:8080
```

---

## 8. HTTPS (optional, hostname required)

1. Point a DNS A record at the VM public IP.
2. Install Caddy; use `deploy/azure/Caddyfile.example`.
3. Open NSG **443** (and 80 for ACME) **only** after TLS is planned.
4. Set `ROADVISION_SECURE_COOKIES=true` and `ROADVISION_TRUSTED_ORIGINS=https://your.hostname`.
5. Recreate the API container so env changes apply.

Without a hostname, **stay on SSH tunnel**.

---

## 9. Monitoring

```bash
docker compose -f docker-compose.yml -f docker-compose.azure.yml ps
docker stats --no-stream
free -h
df -h
docker compose -f docker-compose.yml -f docker-compose.azure.yml logs -f worker
```

Watch for OOM kills (`dmesg | tail`), worker restarts, and B-series throttling (jobs suddenly much slower).

---

## 10. Backups

Compose named volumes live on the VM disk. Minimal backup approach (no extra Azure services):

```bash
# Example: archive volumes while stack is stopped or briefly paused
docker compose -f docker-compose.yml -f docker-compose.azure.yml stop
sudo tar -C /var/lib/docker/volumes -czf ~/roadvision-volumes-$(date +%F).tgz \
  roadvision_uploads_data/_data \
  roadvision_api_data/_data \
  roadvision_jobs_data/_data \
  roadvision_models_data/_data
docker compose -f docker-compose.yml -f docker-compose.azure.yml start
# Copy the tarball off-box via scp
```

Snapshotting the OS disk in Azure is possible but **adds cost** — avoid unless needed.

---

## 11. Updates and rollback

```bash
cd ~/roadvision
git fetch origin && git checkout main && git pull --ff-only
docker compose -f docker-compose.yml -f docker-compose.azure.yml up -d --build
```

Rollback: `git checkout <previous-sha>` and rebuild. Volumes persist across image updates unless you run `docker compose down -v` (**do not**).

---

## 12. Start / stop / deallocate (cost control)

| Action | Effect on compute bill | Disk / public IP |
|---|---|---|
| `sudo shutdown` inside Linux | VM may still be **allocated** → **compute can still bill** | Disk bills |
| **Deallocate** in Azure (`az vm deallocate` / portal Stop) | Compute **stops** | Disk (and often Standard IP) **still bill** |
| Delete resource group | Stops almost all related charges after deletion completes | Data gone |

```bash
./deploy/azure/deallocate-vm.sh   # preferred between demos
./deploy/azure/start-vm.sh
ROADVISION_AZURE_APPROVE=YES ./deploy/azure/cleanup.sh   # full teardown
```

---

## 13. Resource cleanup checklist

After a project ends:

1. `ROADVISION_AZURE_APPROVE=YES ./deploy/azure/cleanup.sh` **or** portal-delete `roadvision-rg`.
2. Confirm no leftover disks, public IPs, NICs, or NSGs outside the group.
3. Check Cost Analysis for residual meters for a few days.
4. Remove local SSH tunnel configs / known_hosts entries as needed.

---

## 14. Verification checklist (run on Azure — do not claim until done)

1. All three containers healthy.
2. `curl -fsS http://127.0.0.1:8080/health` → 200.
3. Login with admin credentials (via tunnel).
4. Unauthenticated API → 401.
5. Upload a **short** test video.
6. Job completes on CPU.
7. H.264 playback works.
8. HTTP Range seeking works.
9. Artifact download works.
10. Logout invalidates session.
11. `docker compose restart` preserves volumes/data.
12. `docker stats` / `free -h` remain acceptable (no sustained OOM).

---

## 15. Troubleshooting

| Symptom | Likely cause | Mitigation |
|---|---|---|
| `NotAvailableForSubscription` | Student SKU restriction | Try listed free SKUs (too small) or another size/region; check quota |
| API restart: Argon2 hash error | Compose hash interpolation | Use `env_file`; single-quoted `$argon2id$…`; no `$$` |
| CSRF / login failures | Wrong `TRUSTED_ORIGINS` | Match exact browser origin (tunnel vs HTTPS) |
| OOM / worker killed | 4 GiB too small | Swap, shorter video, raise to B2ms |
| Extremely slow inference | B-series credit exhaustion | Shorter jobs; idle/deallocate; accept throttle |
| Cannot reach UI publicly | By design | Use SSH tunnel or configure Caddy + NSG 443 |
| Charges while “stopped” | Guest shutdown ≠ deallocate; disk/IP remain | Use Azure deallocate; delete IP if unused |

---

## 16. What this milestone does **not** do

- No AKS, App Service, Container Apps, ACR, Front Door, or Application Gateway.
- No Spot VMs without explicit approval.
- No automatic creation of Azure resources from CI.
- No claim that linux/amd64 was verified until you build on the Azure VM.
