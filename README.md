# RoadVision

[![Tests](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml/badge.svg)](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml)
[![Version](https://img.shields.io/github/v/tag/amedeone03/roadvision?label=version&sort=semver)](https://github.com/amedeone03/roadvision/releases/tag/v2.0.0)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

**Experimental dashcam video analysis** — detect and track road users, associate them with classical lane geometry, and record image-space approach-evidence episodes in a single pass. Results ship through a CLI and an authenticated web app with H.264 playback.

Portfolio stack for **ML Engineering / Data Engineering / MLOps / Applied AI**: FastAPI jobs, background worker, Docker Compose, CI, and a verified Azure Linux VM deployment.

> Not a collision-warning product. Not safety-certified ADAS. Not physical time-to-collision.

<p align="center">
  <img src="assets/portfolio/04-annotated-playback.png" alt="RoadVision annotated playback results" width="920" />
</p>

<p align="center">
  <a href="assets/portfolio/demo-walkthrough.mp4"><strong>Watch the 30s product walkthrough</strong></a>
  ·
  <a href="docs/ARCHITECTURE.md">Architecture</a>
  ·
  <a href="#quick-start-docker">Quick start</a>
  ·
  <a href="#verified-engineering-results">Results</a>
  ·
  <a href="docs/EVALUATION_STATUS.md">Limitations</a>
  ·
  <a href="docs/PORTFOLIO.md">CV notes</a>
</p>

**Stack:** Python · PyTorch · YOLO11n · ByteTrack · FastAPI · SQLite · React · Docker Compose · Azure VM (CPU)

## Product demo

Real UI captures from the local Docker stack (password never shown):

| Login | Upload | Processing |
|---|---|---|
| ![Login](assets/portfolio/01-login.png) | ![Upload](assets/portfolio/02-upload-dashboard.png) | ![Processing](assets/portfolio/03-processing.png) |

| Annotated playback | Summary | Downloads |
|---|---|---|
| ![Playback](assets/portfolio/04-annotated-playback.png) | ![Summary](assets/portfolio/05-summary-metrics.png) | ![Downloads](assets/portfolio/06-downloads.png) |

- Walkthrough video: [`assets/portfolio/demo-walkthrough.mp4`](assets/portfolio/demo-walkthrough.mp4) (~30s, H.264)
- Capture notes: [docs/DEMO.md](docs/DEMO.md)
- Legacy CLI GIF (still valid): [assets/demo.gif](assets/demo.gif)

## What it does

- **Detection** — pretrained YOLO11n (person, bicycle, car, motorcycle, bus, truck)
- **Tracking** — Ultralytics ByteTrack
- **Lane analysis** — classical geometry → `IN_LANE` / `OUT_LANE` / `UNKNOWN`
- **Approach-evidence episodes** — image-space scale-growth patterns (experimental)
- **Outputs** — `annotated.mp4`, `observations.csv`, `events.csv`, `metadata.json`, plus browser `playback.mp4`
- **Web app** — admin login → upload → async job → seekable playback → downloads
- **Ops** — Compose (`frontend` / `api` / `worker`), auth/CSRF/quotas, Azure SSH-tunnel deploy

## Architecture

<p align="center">
  <img src="assets/portfolio/architecture-overview.svg" alt="RoadVision architecture overview" width="920" />
</p>

```mermaid
flowchart LR
  B[Browser] --> N[Nginx + React]
  N --> A[FastAPI]
  A --> Q[(SQLite jobs)]
  A --> U[(uploads)]
  W[CPU worker] --> Q
  W --> C[YOLO11n + ByteTrack + lane]
  C --> J[(jobs artifacts)]
  W --> F[FFmpeg H.264]
  F --> J
  N -.->|auth Range / downloads| J
```

Sync path: browser → API (auth, upload, status, Range streaming).  
Async path: worker claims jobs, runs inference on CPU, packages playback. The React UI does **not** run YOLO.

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start (Docker)

```bash
cp .env.example .env
# Set ROADVISION_ADMIN_USERNAME, ROADVISION_ADMIN_PASSWORD_HASH, ROADVISION_SESSION_SECRET
# python -m backend.hash_password
docker compose up --build
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) (localhost-only). Azure guide: [docs/DEPLOYMENT_AZURE.md](docs/DEPLOYMENT_AZURE.md).

## Verified engineering results

Operational verification — **not** a scientific accuracy benchmark.

| Check | Result |
|---|---|
| Python tests (Milestone 10) | **392 passed** |
| Frontend tests | **9 passed** |
| Packaging | Docker Compose · 3 services |
| Cloud deploy | Azure Linux x64 · `Standard_B2s_v2` · CPU-only YOLO11n |

**One measured Azure short-video run** (not real-time, not a statistical benchmark):

| Workload | Measurement |
|---|---|
| 180 frames · 1920×1080 · 29.97 fps (~6.006 s) | Analysis **25.79 s** (**6.98 fps**) |
| Upload → completed (incl. packaging) | **~46 s** wall clock |
| Worker memory / job size | **~929 MiB** / **~20 MiB** |
| Playback | H.264/yuv420p · HTTP **206** Range · browser seek OK |

Source: [docs/AZURE_PERFORMANCE.md](docs/AZURE_PERFORMANCE.md).

Repeated local measurements, with the raw data and the command: [docs/BENCHMARK.md](docs/BENCHMARK.md).

Lane labels and approach-evidence episodes remain **experimental**. They are **not** validated collision warnings, near-miss detections, or physical TTC. Evaluation status: [docs/EVALUATION_STATUS.md](docs/EVALUATION_STATUS.md).

## Engineering decisions

- API/worker split with flock locking, timeouts, and interrupted-job recovery
- The worker encodes the annotated video once, as H.264, so `playback.mp4` needs no second encode; the CLI default stays OpenCV mp4v
- Private single-admin auth (Argon2id, CSRF, rate limits, quotas) — not multi-tenant SaaS
- Same Compose stack on Azure; SSH tunnel first; deallocate between demos

## CLI and local development

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m roadvision run --input path/to/video.mp4 --output runs/demo --max-frames 100
```

Default device is `mps` (pass `--device cpu` or `cuda` as needed). Env templates: [`.env.example`](.env.example), Azure: [`.env.azure.example`](.env.azure.example).

```bash
python -m pytest tests -q
cd frontend && npm test && npm run typecheck && npm run build
```

Python lint: `pip install ruff==0.17.8`, then `ruff check .`

With Docker running, `python3 docker/smoke_test.py` builds the images and tests them from login to playback. It uses its own containers, volumes and credentials, and leaves your `.env` alone.

## Repository map

| Path | Contents |
|---|---|
| `roadvision/` · `src/` | CLI + perception helpers |
| `backend/` · `frontend/` | API, worker, React UI |
| `docker-compose*.yml` · `deploy/azure/` | Local + Azure packaging |
| `docs/` | Architecture, Azure, evaluation, portfolio, release |
| `assets/portfolio/` | UI screenshots + walkthrough |
| `tests/` · `.github/workflows/` | Automated checks |

## License

AGPL-3.0-only for original RoadVision source ([LICENSE](LICENSE)). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
