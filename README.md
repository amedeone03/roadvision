# RoadVision

[![Tests](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml/badge.svg)](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml)

**RoadVision** is an experimental dashcam video analysis stack. It runs object detection, multi-object tracking, classical lane association, and image-space approach-evidence episodes in a single pass, then exposes the results through a CLI and an authenticated web application.

It is a portfolio system for ML engineering and MLOps practice: FastAPI job orchestration, a background worker, Docker Compose, CI, and a verified Azure VM deployment. It is **not** a collision-warning product, not safety-certified ADAS, and not a source of physical time-to-collision.

## Demo

![RoadVision demonstration](assets/demo.gif)

Yellow is `IN_LANE`, green is `OUT_LANE`, and gray is `UNKNOWN`. Approach text on a box is experimental image-space evidence, not distance or a warning.

Screenshot and recording guidance: [docs/DEMO.md](docs/DEMO.md). Existing media lives in `assets/` (`demo.gif`, `architecture.svg`, `limitations.png`).

## Capabilities

- **Detection** — pretrained YOLO11n (person, bicycle, car, motorcycle, bus, truck)
- **Tracking** — Ultralytics ByteTrack (`configs/bytetrack_threshold.yaml`)
- **Lane analysis** — classical geometry with temporal filtering; labels `IN_LANE` / `OUT_LANE` / `UNKNOWN`
- **Approach-evidence episodes** — image-space scale-growth patterns (not validated collision or near-miss labels)
- **CLI** — `python -m roadvision run` writes `annotated.mp4`, `observations.csv`, `events.csv`, `metadata.json`
- **Web app** — authenticated upload → async job → H.264 browser playback and artifact downloads
- **Ops** — Docker Compose, worker locking/timeouts, quotas, Azure Linux VM deployment via SSH tunnel

YOLO11n and ByteTrack are upstream components. RoadVision’s original work is the lane path, association and evidence rules, job API/worker packaging, and deployment hardening.

## System architecture

```mermaid
flowchart LR
  Browser["User browser"] -->|HTTPS or SSH tunnel| Nginx["Nginx + React frontend"]
  Nginx -->|/api /health| API["FastAPI API"]
  API -->|"sync: auth, upload, job CRUD, Range streaming"| SQLite[(SQLite jobs + sessions)]
  API --> Uploads[(uploads volume)]
  API --> Jobs[(jobs volume)]
  Worker["Background worker"] -->|"async claim + lock"| SQLite
  Worker --> Uploads
  Worker --> CLI["RoadVision inference CLI"]
  CLI --> Jobs
  Worker --> FFmpeg["FFmpeg H.264 packaging"]
  FFmpeg --> Jobs
  Nginx -.->|"authenticated playback / downloads"| Jobs

  subgraph Docker["Docker Compose services"]
    Nginx
    API
    Worker
  end
```

Synchronous path: browser → Nginx → FastAPI (auth, CSRF, upload, job status, artifact Range/download).  
Asynchronous path: worker claims a queued job, runs RoadVision inference on CPU (in Docker), packages `playback.mp4`, then the API streams results. The React UI never runs YOLO.

Persistent Compose volumes: `uploads_data`, `api_data` (SQLite + lock), `jobs_data`, `models_data`. Full diagram and boundaries: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology stack

| Layer | Choices |
|---|---|
| Perception | PyTorch, Ultralytics YOLO11n, ByteTrack, OpenCV |
| Application | Python 3.12, FastAPI, SQLite, FFmpeg |
| Frontend | React, TypeScript, Vite, Nginx |
| Packaging | Docker Compose (api, worker, frontend) |
| Cloud | Azure Linux VM (`Standard_B2s_v2`), SSH-tunnel access |
| Quality | pytest, Vitest, GitHub Actions |

## Quick start (Docker)

Prerequisites: Docker Engine with Compose v2.

```bash
cp .env.example .env
# Set ROADVISION_ADMIN_USERNAME, ROADVISION_ADMIN_PASSWORD_HASH, ROADVISION_SESSION_SECRET
# Hash a password: python -m backend.hash_password
docker compose up --build
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) and sign in. The stack binds the UI to localhost only.

| Service | Role |
|---|---|
| `frontend` | Nginx serves the React build; proxies `/api/` and `/health` |
| `api` | FastAPI uploads/jobs/artifacts; does **not** load YOLO |
| `worker` | CPU inference + FFmpeg packaging |

```bash
docker compose ps
docker compose logs -f worker
docker compose down          # keep volumes
docker compose down -v       # delete volumes
```

CLI-only and three-terminal local workflows: see [Installation details](#installation-cli-and-local-dev) below. Azure: [docs/DEPLOYMENT_AZURE.md](docs/DEPLOYMENT_AZURE.md).

## Processing workflow

1. Authenticate (HttpOnly session + CSRF).
2. Upload an MP4 (`POST /api/videos`).
3. Create a job (`POST /api/jobs` → `queued`).
4. Worker claims the job (`running`), runs `python -m roadvision run`, then packages H.264 `playback.mp4`.
5. Job becomes `completed` only after packaging succeeds.
6. UI plays `playback.mp4` (HTTP Range / 206) and offers downloads of the four analysis artifacts.

Job states: `queued` → `running` → `completed` | `failed`.

## Engineering decisions

- **Single-pass pipeline** — one detector/tracker pass; lane and evidence run on that stream.
- **API/worker split** — the API stays responsive; inference runs in an isolated worker process with flock-based single-worker locking, crash recovery for interrupted `running` jobs, and per-job timeouts.
- **Playback packaging** — OpenCV `annotated.mp4` is kept for analysis; FFmpeg produces browser-seekable H.264/yuv420p `playback.mp4`.
- **Private demo auth** — one Argon2id admin, SQLite sessions, CSRF Origin allow-list, login rate limits, upload/job/storage quotas. Not multi-tenant SaaS.
- **Compose + Azure VM** — reuse the same three services on a student-tier VM; no Kubernetes, no managed GPU, no public app ports by default (SSH tunnel first).

## Testing and performance

```bash
python -m pytest tests -q
cd frontend && npm test && npm run typecheck && npm run build
docker compose config
```

CI on `main` / PRs runs the Python suite on Ubuntu + Python 3.12. Tests assert implemented behaviour; they do **not** certify driving performance.

### Verified Azure measurement (one short clip)

Measured on **Azure `Standard_B2s_v2`**, Ubuntu 24.04 x64, **CPU-only** YOLO11n/PyTorch (Milestone 9). This is **one run**, not a statistical benchmark, and **not** real-time inference.

| Item | Value |
|---|---|
| Input | 180 frames, 1920×1080, 29.97 fps (~6.006 s) |
| Analysis (`timing.elapsed_seconds`) | 25.79 s |
| Effective analysis throughput | 6.98 fps |
| Upload → completed (incl. packaging) | ~46 s |
| Worker memory (observed) | ~929 MiB |
| Job output size | ~20 MiB |
| Playback | H.264 / yuv420p; HTTP 206 Range; browser play/seek OK |

Details: [docs/AZURE_PERFORMANCE.md](docs/AZURE_PERFORMANCE.md). Local Apple Silicon profiling remains in [docs/performance_baseline.md](docs/performance_baseline.md).

## Azure deployment

The Compose stack was deployed and verified on a Sweden Central Linux VM (`Standard_B2s_v2`), accessed through an SSH tunnel. Prefer **deallocate** between demos so compute stops billing; OS disk and static public IP can still incur small charges.

Guide: [docs/DEPLOYMENT_AZURE.md](docs/DEPLOYMENT_AZURE.md). Do not expose the HTTP-only authenticated UI on the public internet without TLS and further review.

## Evaluation status

- Frozen independent evaluation dataset preparation, annotation/QC tooling, and metric infrastructure exist under `evaluation/`.
- **Independent annotation/adjudication was not fully completed.**
- **No verified held-out detection/tracking accuracy is established.**
- Development proxy metrics (including any mAP/IDF1/HOTA-style tables in evaluation notes) are **model-assisted** and must **not** be reported as verified model performance.

Approach-evidence episodes are **not** validated collision warnings, near-miss detections, or physical TTC estimates. See [docs/EVALUATION_STATUS.md](docs/EVALUATION_STATUS.md).

## Limitations and responsible use

![RoadVision lane-association limitation](assets/limitations.png)

- Lane coverage is limited; `UNKNOWN` is common under dashes, occlusion, or weak geometry.
- Tracker IDs can fragment; a repeated id is not proof of one physical object.
- Image-space expansion does not prove that a vehicle is approaching.
- Single-worker, single-admin, single-host demo — not production multi-tenant scale.
- Do not use RoadVision for driving-safety decisions.

## Repository structure

| Path | Contents |
|---|---|
| `roadvision/` | CLI application |
| `backend/` | FastAPI API, worker, packaging, auth helpers |
| `frontend/` | React + TypeScript UI |
| `src/` | Lane, association, and motion algorithms |
| `configs/` | Runtime and tracker settings |
| `docker/`, `docker-compose*.yml` | Container images and Compose |
| `deploy/azure/` | Gated Azure VM scripts |
| `docs/` | Architecture, Azure, evaluation, demo, portfolio, release |
| `evaluation/` | Protocols, manifests, metric tooling |
| `tests/` | Automated tests |
| `data/`, `runs/` | Local media and outputs (gitignored) |

Portfolio summary for CVs: [docs/PORTFOLIO.md](docs/PORTFOLIO.md). Release checklist: [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md). History: [docs/development_history.md](docs/development_history.md).

## Installation (CLI and local dev)

Tested with Python 3.12. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
python -m roadvision run --input path/to/video.mp4 --output runs/demo --max-frames 100
```

Default device is `mps`. On machines without Metal, pass `--device cpu` or `--device cuda`. Requested accelerators do not silently fall back to CPU.

Three-terminal web stack (Node.js 20+):

```bash
python -m uvicorn backend.main:app --reload   # terminal 1
python -m backend.worker                     # terminal 2
cd frontend && npm install && npm run dev    # terminal 3 → http://localhost:5173
```

Interactive API docs are off by default (`ROADVISION_ENABLE_DOCS=true` to enable). Environment variables and security setup are documented in `.env.example` and the Security section of earlier releases; validate with `python -m backend.check_auth_config`.

## License

Original RoadVision source is licensed under the GNU Affero General Public License, version 3 only ([LICENSE](LICENSE)). Ultralytics / YOLO11n / tracker terms: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
