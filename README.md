# RoadVision

[![Tests](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml/badge.svg)](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml)
[![Version](https://img.shields.io/github/v/tag/amedeone03/roadvision?label=version&sort=semver)](https://github.com/amedeone03/roadvision/releases/tag/v2.1.0)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](LICENSE)

RoadVision is a computer vision pipeline for dashcam video, with the engineering to run and measure it. It detects and tracks road users, relates them to the ego lane, and records when a vehicle appears to grow in the image. It runs from the command line or as a containerized web app with a background worker.

- **Measured accuracy:** scored on 24 public city drives with independent labels. It finds 57% of labeled vehicles, up from 39% in v2.1, and 94% of the vehicle boxes it reports are right.
- **Measured speed:** web jobs finish 1.25 to 1.29 times as fast as before, with identical data files.
- **Tested as shipped:** CI builds the Docker images and runs a job from sign-in to playback.

> **Experimental.** RoadVision is not a collision-warning system or a safety-certified ADAS, and it does not estimate physical time to collision.

<p align="center">
  <a href="assets/portfolio/demo-walkthrough.mp4"><img src="assets/portfolio/demo-walkthrough.gif" alt="Walkthrough of the RoadVision web app: sign in, upload a clip, watch the annotated video, jump to an episode, and check the summary and downloads" width="920" /></a>
</p>

<p align="center">
  <a href="https://amedeone03.github.io/roadvision/"><strong>Live demo</strong></a>
  ·
  <a href="assets/portfolio/demo-walkthrough.mp4"><strong>Walkthrough video (43 seconds)</strong></a>
  ·
  <a href="#results">Results</a>
  ·
  <a href="#limitations">Limitations</a>
  ·
  <a href="#quick-start">Quick start</a>
  ·
  <a href="docs/README.md">Documentation</a>
</p>

The [live demo](https://amedeone03.github.io/roadvision/) shows saved results from one real run, with nothing to install. Its clip is a [public-domain time-lapse](docs/DEMO.md#footage), so traffic moves about six times faster than it really did.

## What it does

| Step | Method |
|---|---|
| Detection | Pretrained YOLO11s at 960 pixels: person, bicycle, car, motorcycle, bus, truck |
| Tracking | ByteTrack, through Ultralytics |
| Lane association | Classical lane geometry. Each object is `IN_LANE`, `OUT_LANE` or `UNKNOWN` |
| Approach evidence | Episodes in which a tracked box in the ego lane keeps growing. This is an image-space pattern, not a distance or a speed |

Each run writes `annotated.mp4`, `observations.csv` (one row per tracked object per frame), `events.csv` (one row per episode) and `metadata.json` (configuration, counts and timing).

The web app adds sign-in, uploads, a job queue, playback with seeking, a timeline for jumping to approach-evidence episodes, and downloads.

| Upload | Summary | Downloads |
|---|---|---|
| ![Upload](assets/portfolio/02-upload-dashboard.png) | ![Summary](assets/portfolio/05-summary-metrics.png) | ![Downloads](assets/portfolio/06-downloads.png) |

## Results

### Accuracy

Detection and tracking were scored on [Argoverse-HD](evaluation/argoverse_hd.md): 24 drives and 15,062 frames, with labels that nobody on this project drew. The models are the stock YOLO11 files, and nothing was trained on these drives.

| Class | Model | Precision | Recall | HOTA | IDF1 |
|---|---|---:|---:|---:|---:|
| Vehicles (car, bus, truck) | YOLO11s at 960 (default) | 0.943 | 0.568 | 0.538 | 0.630 |
| Vehicles (car, bus, truck) | YOLO11n at 640 (v2.1) | 0.928 | 0.390 | 0.427 | 0.492 |
| People | YOLO11s at 960 (default) | 0.835 | 0.384 | 0.369 | 0.468 |
| People | YOLO11n at 640 (v2.1) | 0.859 | 0.177 | 0.231 | 0.269 |

The default was chosen from [eleven combinations](evaluation/argoverse_hd.md#larger-inputs-and-bigger-models) on these same drives, so its scores are slightly optimistic. It costs speed: the pipeline runs at 0.41 times the v2.1 rate on the Mac’s CPU, and 0.64 times on its GPU.

Four fifths of the vehicles it still misses are 50 pixels tall or less, so small or far away. Share of labeled vehicles found, by height in the image:

| Model | Up to 25 px | 25–50 px | 50–100 px | Over 100 px |
|---|---:|---:|---:|---:|
| Default | 16.6% | 44.8% | 75.7% | 92.2% |
| v2.1 | 1.0% | 19.1% | 54.2% | 87.0% |

Precision and recall are at IoU 0.50 and the default 0.25 confidence. On the v2.1 results, the metric code agrees with the reference tool TrackEval on every value compared. The drives come from two US cities, so the scores do not predict every camera or road. The labels say nothing about lanes or approach episodes, whose accuracy is not measured. See [all classes, limits and commands](evaluation/argoverse_hd.md).

### Speed

Web jobs used to draw a lane overlay that was thrown away, and encoded the video twice. Removing both, with a faster encoder preset, gave the same detections in less time. Medians of five runs on a 25-second 1080p clip, measured with the v2.1 model:

| Upload queued to result ready | Before | Now | Gain |
|---|---:|---:|---:|
| Mac (Apple M4), GPU | 23.88 s | 19.14 s | 1.25 times |
| Linux container limited to 1.5 CPUs, same Mac | 82.18 s | 63.67 s | 1.29 times |

The container uses the Azure worker’s limits but not its processor, so this is not an Azure speed. The only [Azure measurement](docs/AZURE_PERFORMANCE.md) is a single run from before these changes: 180 frames in 25.79 s (6.98 frames per second, startup included) on a two-core VM without a GPU.

The command-line pipeline processed the same clip at about 24 frames per second on the Mac’s GPU, or 37 with the v2.1 model, not counting startup. An experimental Core ML backend was 1.26 times as fast as PyTorch on another drive. The [speed benchmark](docs/BENCHMARK.md) has the ranges, method and raw data.

## Limitations

- **Small and distant road users are still often missed**, as the table above shows. Most vehicles under 50 pixels tall, and most people, are not found.
- **Lane labels are often missing.** On the reference drive, a 1,728-frame video found online, 76% of observations are `UNKNOWN` (67% with the v2.1 model, which tracks fewer distant vehicles). Most of those vehicles are above the fitted lane area, or the frame has no accepted lane.
- **Approach episodes are not validated.** A manual review of all eight episodes that v2.1 found on that drive could not confirm a physical approach in any of them.
- **ByteTrack’s low-confidence stage is inactive.** Detections below 0.25 are dropped before tracking, so the stage meant to use them receives none. Lowering the threshold to 0.10 raised vehicle HOTA by only 0.003 and false vehicle boxes by 35%, so the default stayed.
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
- Every complete accuracy run is [recorded](evaluation/experiments/README.md) with its settings, model checksum, versions and scores. CI fails when the detector settings have no recorded score or a clearly lower one, and when the models' output on a test scene changes. It does not measure accuracy itself

## Quick start

### Command line

You need Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m roadvision run --input path/to/video.mp4 --output runs/demo --max-frames 100
```

The first run downloads `yolo11s.pt`. For the faster v2.1 model, add `--model yolo11n.pt --image-size 640`. The default device is `mps`, for Apple Silicon. Add `--device cpu` or `--device cuda` on other machines.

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
