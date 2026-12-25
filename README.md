# RoadVision

[![Tests](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml/badge.svg)](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml)
[![Version](https://img.shields.io/github/v/tag/amedeone03/roadvision?label=version&sort=semver)](https://github.com/amedeone03/roadvision/releases/tag/v2.0.0)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

RoadVision analyzes dashcam video. It detects and tracks road users, relates them to the ego lane, and records when a vehicle appears to grow in the image. It runs from the command line or as a web app with a background worker.

> **Experimental.** RoadVision is not a collision-warning system or a safety-certified ADAS, and it does not estimate physical time to collision.

<p align="center">
  <img src="assets/portfolio/04-annotated-playback.png" alt="A finished job in the RoadVision web app, with the annotated video" width="920" />
</p>

<p align="center">
  <a href="assets/portfolio/demo-walkthrough.mp4"><strong>30-second walkthrough</strong></a>
  ·
  <a href="#results">Results</a>
  ·
  <a href="#limitations">Limitations</a>
  ·
  <a href="#quick-start">Quick start</a>
  ·
  <a href="docs/README.md">Documentation</a>
</p>

## What it does

| Step | Method |
|---|---|
| Detection | Pretrained YOLO11n: person, bicycle, car, motorcycle, bus, truck |
| Tracking | ByteTrack, through Ultralytics |
| Lane association | Classical lane geometry. Each object is `IN_LANE`, `OUT_LANE` or `UNKNOWN` |
| Approach evidence | Episodes in which a tracked box in the ego lane keeps growing. This is an image-space pattern, not a distance or a speed |

Each run writes `annotated.mp4`, `observations.csv` (one row per tracked object per frame), `events.csv` (one row per episode) and `metadata.json` (configuration, counts and timing).

The web app adds sign-in, uploads, a job queue, playback with seeking, and downloads.

| Upload | Summary | Downloads |
|---|---|---|
| ![Upload](assets/portfolio/02-upload-dashboard.png) | ![Summary](assets/portfolio/05-summary-metrics.png) | ![Downloads](assets/portfolio/06-downloads.png) |

## Results

### Speed

Medians of five runs on an Apple M4 laptop in normal use, at 1920×1080. The rate leaves out startup.

| Setup | Video | Frames per second (lowest–highest) |
|---|---|---:|
| PyTorch, GPU | Public clip, 600 frames | 33.48 (32.91–34.85) |
| PyTorch, CPU | Public clip, 600 frames | 28.92 (26.51–29.18) |
| PyTorch, GPU | Reference drive, 1,728 frames | 38.23 (37.31–39.16) |
| ONNX Runtime with Core ML, experimental | Reference drive, 1,728 frames | 48.14 (46.25–49.32) |

The method, raw data and command are in the [speed benchmark](docs/BENCHMARK.md).

On a two-core Azure VM without a GPU, one 180-frame 1080p clip took 25.79 s to analyze (6.98 frames per second, startup included). That is a [single run](docs/AZURE_PERFORMANCE.md), not a benchmark.

### Accuracy

No independently verified accuracy is published yet. An evaluation against public, independently labeled driving video is in progress. Until it is finished, treat every accuracy figure in this repository as exploratory. The [evaluation status](docs/EVALUATION_STATUS.md) explains what each one can support.

## Limitations

- **Lane labels are often missing.** On the reference drive, 67% of observations are `UNKNOWN`. Most of those vehicles are above the fitted lane area, or the frame has no accepted lane.
- **Approach episodes are not validated.** A manual review of all eight episodes on that drive could not confirm a physical approach in any of them.
- **ByteTrack’s low-confidence stage is inactive.** Detections below 0.25 are dropped before tracking, so the stage meant to recover them receives none.
- **One job at a time.** The web app is built for one administrator and one worker on one machine.

## Architecture

<p align="center">
  <img src="assets/portfolio/architecture-overview.svg" alt="Browser, Nginx, FastAPI, SQLite job queue, and a worker that runs the analysis" width="920" />
</p>

The API accepts uploads and creates jobs. A separate worker runs the same command-line pipeline and prepares the video for the browser, so requests never wait for inference. [Architecture](docs/ARCHITECTURE.md) has the services, data flow and security boundary.

## Engineering decisions

- API/worker split with flock locking, timeouts, and interrupted-job recovery
- The worker encodes the annotated video once, as H.264, so `playback.mp4` needs no second encode; the CLI default stays OpenCV mp4v
- Private single-admin auth (Argon2id, CSRF, rate limits, quotas) — not multi-tenant SaaS
- Same Compose stack on Azure; SSH tunnel first; deallocate between demos
- Stopping the worker also stops its analysis process and marks the job failed before the lock is released
- The worker checks the model file’s SHA-256 before loading it, and its health check fails when the loop stalls
- CI runs lint, the Python and frontend tests, and a container test from sign-in to playback

## Quick start

### Command line

You need Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m roadvision run --input path/to/video.mp4 --output runs/demo --max-frames 100
```

The first run downloads `yolo11n.pt`. The default device is `mps`, for Apple Silicon. Add `--device cpu` or `--device cuda` on other machines.

### Web app

You need Docker, and the Python environment above to create the password hash.

```bash
cp .env.example .env
python -m backend.hash_password                                   # paste into ROADVISION_ADMIN_PASSWORD_HASH
python -c "import secrets; print(secrets.token_urlsafe(48))"      # paste into ROADVISION_SESSION_SECRET
docker compose up --build
```

Keep the single quotes around the hash in `.env`. Then open <http://127.0.0.1:8080> and sign in as `admin`. The app is reachable from this machine only.

To run it without Docker, or to run the tests, see [Development](docs/DEVELOPMENT.md). For a cloud VM, see [Azure deployment](docs/DEPLOYMENT_AZURE.md).

## Repository map

| Path | Contents |
|---|---|
| `roadvision/`, `src/` | Command-line pipeline; lane, motion and episode code |
| `backend/`, `frontend/` | API and worker; React interface |
| `configs/` | Pipeline, tracker and benchmark settings |
| `docker/`, `docker-compose*.yml`, `deploy/azure/` | Images, Compose files and Azure scripts |
| `evaluation/` | Annotation protocol, frozen dataset records and scoring tools |
| `scripts/` | [Benchmarks and research scripts](scripts/README.md); the app does not import them |
| `tests/` | Python tests |
| `docs/` | [Documentation index](docs/README.md) |

## License

AGPL-3.0-only for original RoadVision source ([LICENSE](LICENSE)). Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
