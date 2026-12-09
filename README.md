# RoadVision

[![Tests](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml/badge.svg)](https://github.com/amedeone03/roadvision/actions/workflows/tests.yml)

RoadVision is an experimental system for analyzing a driving video. One forward pass detects road users, tracks them, associates each track with a classical lane fit, and records image-space approach evidence.

It is not a validated collision-warning system, not safety-certified driver assistance, and not a source of physical time-to-collision. A completed event is an algorithmic pattern in the image. Do not use it to control a vehicle.

The development history and the current roadmap are in [Development history](docs/development_history.md).

## Demonstration

![RoadVision demonstration](assets/demo.gif)

Yellow is `IN_LANE`, green is `OUT_LANE`, and gray is `UNKNOWN`. Approach text on a box is experimental image-space evidence, not a distance or a warning.

## Features

Each frame is processed once. Lane geometry and detection run on that frame, then association, motion, and evidence run per track. A new run starts with new detector, lane, and motion state.

- **Detection.** Pretrained YOLO11n, limited to person, bicycle, car, motorcycle, bus, and truck.
- **Tracking.** Ultralytics ByteTrack, using `configs/bytetrack_threshold.yaml`.
- **Lane analysis.** Classical lane detection, temporal filtering, and conservative vehicle-to-lane association. The labels are `IN_LANE`, `OUT_LANE`, and `UNKNOWN`.
- **Approach events.** Five-frame scale growth, an inverse-expansion proxy, and stabilized evidence episodes. These are image-space observations, not measured time to collision.

YOLO11n and ByteTrack are existing components. The RoadVision work is the lane path, the association and evidence rules, and the single-pass application around them.

![RoadVision architecture](assets/architecture.svg)

## Installation

Tested with Python 3.12.16. Run the commands from the repository root. `requirements.txt` pins PyTorch, Ultralytics, OpenCV, and pytest.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -c "from ultralytics import YOLO; YOLO('yolo11n.pt')"
```

The last command downloads `yolo11n.pt` into the working directory. The application expects that file before it builds the detector. Weights, raw videos, extracted frames, and generated run directories are not stored in Git.

The default device is `mps`. On a machine without Apple Metal, pass `--device cpu` or `--device cuda`. If `mps` or `cuda` is requested and unavailable, the run stops. It does not switch to CPU.

## CLI

```bash
python -m roadvision run --input path/to/video.mp4 --output runs/demo --max-frames 100
```

`--max-frames 100` is a short smoke test. Omit it to process the whole file. Flags override the loaded settings for that process only. Omit `--config` to use the built-in defaults, or pass `--config configs/roadvision.yaml`.

| Flag | Effect |
|---|---|
| `--input` | Driving video. Overrides `video.input_path`. |
| `--output` | Directory for the four outputs. Overrides `video.output_dir`. |
| `--config` | YAML configuration. |
| `--device cpu\|mps\|cuda` | Inference device. |
| `--backend pytorch\|onnx-coreml` | Inference backend. `pytorch` is the default. |
| `--model` | Weights or ONNX file. |
| `--max-frames` | Stop after this many frames. |
| `--profile` | Write frame timings and synchronize MPS or CUDA after inference. |

A missing video, missing weights, or unavailable accelerator prints `error: ...` and exits with status 1.

The input is one video file that OpenCV can read. The output directory receives:

- `annotated.mp4` — lane polygon, track id, class, lane color, and any approach label, plus an on-frame disclaimer.
- `observations.csv` — one row per tracked object, including lane status, growth, approach state, evidence, and event state.
- `events.csv` — completed evidence episodes. Zero rows is a valid result.
- `metadata.json` — effective configuration, video properties, counts, and timing.

## Inference backends

PyTorch is the default and the backend used for the published recording. An experimental ONNX Runtime Core ML session is available on Apple Silicon with `--backend onnx-coreml`, `--device cpu`, and an existing static FP32 `yolo11n.onnx`. It is not selected unless you ask for it, and it does not fall back to PyTorch. Setup and the known numerical differences are in [Optional Core ML backend](docs/optional_coreml_backend.md).

## Project status

RoadVision v1.0 is the CLI above. Phase 0 recorded Apple Silicon profiling and the experimental Core ML path. Phases 1.1–1.4 froze a six-recording evaluation dataset. Phase 1.5 built the metrics, a 39-frame development subset, Person A review tooling, an automated second pass, and proxy diagnostics.

The proxy numbers are **not** independently validated accuracy. No held-out benchmark accuracy has been established. The full independent evaluation remains incomplete until a second person adjudicates the subset.

## Local web application

The FastAPI backend accepts uploads and creates jobs. A separate worker runs the existing RoadVision CLI. The React frontend uploads a video, starts analysis, polls job status, and shows a results dashboard for completed jobs.

### Docker Compose (recommended local stack)

Prerequisites: Docker Desktop (or another Docker Engine) with Compose v2.

```bash
cp .env.example .env
# Required: set admin username, Argon2id password hash, and session secret (see Security).
docker compose up --build
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) (port from `ROADVISION_PORT`, default `8080`). If that port is already in use on your machine, set `ROADVISION_PORT` in `.env` (for example `18080`) and reopen the matching URL. Sign in with the administrator username/password from `.env`.

| Service | Role |
|---|---|
| `frontend` | Nginx serves the production React build and reverse-proxies `/api/` and `/health` to the API. Publishes **only** on `127.0.0.1`. |
| `api` | FastAPI/Uvicorn for uploads, jobs, summaries, and artifacts. Does **not** load YOLO. Internal network only. |
| `worker` | Runs `python -m backend.worker` with **CPU** PyTorch, Ultralytics/ByteTrack, OpenCV headless, and FFmpeg. Shares storage with the API. |

Persistent named volumes: `uploads_data`, `api_data`, `jobs_data`, `models_data` (YOLO weights download into `/models` on first worker start). Data survives `docker compose down`. `docker compose down -v` **deletes** those volumes.

```bash
docker compose ps
docker compose logs -f worker
docker compose logs -f api
docker inspect --format='{{.State.Health.Status}}' "$(docker compose ps -q api)"

# Manual cleanup against container storage (dry-run first):
docker compose exec api python -m backend.cleanup
docker compose exec api python -m backend.cleanup --apply

docker compose down          # keep volumes
docker compose down -v       # irreversible volume wipe
```

Linux containers use `ROADVISION_WORKER_DEVICE=cpu`. Native macOS outside Docker may still use `mps`. The Docker images install CPU-only PyTorch wheels (no CUDA). This milestone was exercised on **Docker Desktop linux/aarch64** (Apple Silicon). **linux/amd64 is not claimed as tested** unless you rebuild and verify on amd64 hardware (or explicit `--platform linux/amd64` emulation).

Do not publish an HTTP-only authenticated stack to the public internet. Milestone 8 adds authentication. For a cost-aware Azure VM deployment (SSH tunnel first, optional Caddy HTTPS), see [Azure deployment](docs/DEPLOYMENT_AZURE.md).

### Three-terminal workflow (without Docker)

Requires **Node.js 20+** (Node 22 is fine) for the frontend.

```bash
# Terminal 1 — API
python -m uvicorn backend.main:app --reload

# Terminal 2 — worker (one process only)
python -m backend.worker

# Terminal 3 — frontend
cd frontend
npm install
npm run dev
```

Then open [http://localhost:5173](http://localhost:5173).

Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`, so the browser talks to the frontend origin only. You do not need CORS for local development.

- Frontend: [http://localhost:5173](http://localhost:5173)
- Health: [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)
- Interactive API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### API endpoints

- Upload: `POST /api/videos` (multipart form field `file`, MP4 only)
- Create job: `POST /api/jobs` with JSON `{"video_id": "<uuid>"}`
- Job status: `GET /api/jobs/{job_id}`
- Analysis summary: `GET /api/jobs/{job_id}/summary`
- Artifact file: `GET /api/jobs/{job_id}/artifacts/{artifact_name}`
  - Allowed names: `annotated.mp4`, `playback.mp4`, `observations.csv`, `events.csv`, `metadata.json`
  - Add `?download=true` for a `Content-Disposition: attachment` download
  - Video responses advertise `Accept-Ranges: bytes` so the browser can seek

A successful upload returns HTTP 201 with `video_id`, the original `filename`, `size_bytes`, and `status: uploaded`. Files are stored under `data/uploads/<video_id>/video.mp4`. That directory is gitignored. The client filename is never used as a filesystem path.

A new job returns HTTP 202 with `status: queued`. The worker claims it, runs:

```bash
python -m roadvision run --input data/uploads/<video_id>/video.mp4 --output runs/jobs/<job_id>
```

and writes `annotated.mp4`, `observations.csv`, `events.csv`, and `metadata.json` under `runs/jobs/<job_id>/`. It then packages a browser-compatible `playback.mp4` with FFmpeg (H.264 / yuv420p / `+faststart`). A new job is marked `completed` only after that packaging step succeeds. If packaging fails, the four analysis artifacts are preserved on disk, incomplete `playback.mp4` files are removed, and the job is marked `failed` with a sanitized packaging error.

Job metadata lives in the gitignored SQLite file `data/api/jobs.sqlite`. API responses never include absolute server paths.

When a job completes, the frontend results view shows:

- An HTML5 player sourced from `playback.mp4`
- A summary from `metadata.json` (frames, observations, approach-evidence episodes, duration, resolution/FPS, model/device)
- Download links for the four original analysis artifacts (`annotated.mp4` remains available)

Example artifact download:

```bash
curl -L -o annotated.mp4 \
  "http://127.0.0.1:8000/api/jobs/<JOB_ID>/artifacts/annotated.mp4?download=true"
```

### FFmpeg requirement

Browser packaging needs `ffmpeg` and `ffprobe` on `PATH`.

```bash
# macOS (Homebrew)
brew install ffmpeg

# Debian/Ubuntu
sudo apt-get update && sudo apt-get install -y ffmpeg
```

Optional overrides: `ROADVISION_FFMPEG_BIN`, `ROADVISION_FFPROBE_BIN`, `ROADVISION_PACKAGING_TIMEOUT_SECONDS` (default 600).

### Older completed jobs

Jobs completed before packaging was required may only have `annotated.mp4`. Generate playback without re-running inference:

```bash
python -m backend.package_playback <JOB_ID>
```

Use `--force` to rebuild an existing `playback.mp4`. The command validates the job UUID, requires a completed job with `annotated.mp4`, skips valid existing playback files by default, and updates the job artifact list without changing inference timestamps.

Job states: `queued` → `running` → `completed` or `failed`.

### Worker recovery and timeouts

- A single worker holds an exclusive `flock` on `data/api/worker.lock`. A second worker refuses to start while that lock is held. Stale PID text alone cannot block startup (PID reuse is not treated as a live worker).
- On startup, after acquiring the lock, any jobs left in `running` are marked `failed` with `worker interrupted before completion`. Partial analysis files on disk may be recorded in the job row; they are never treated as a successful completion. Queued jobs are left alone and survive API restarts.
- There is no automatic retry of expensive inference.
- Each RoadVision CLI invocation runs in its own process group with `ROADVISION_WORKER_JOB_TIMEOUT_SECONDS` (default 3600). On timeout the worker sends SIGTERM then SIGKILL to the group so child processes do not keep running.
- H.264 packaging uses `ROADVISION_PACKAGING_TIMEOUT_SECONDS` (default 600). Packaging failure keeps the four analysis artifacts, removes incomplete `playback.mp4` files, and marks the job `failed`.

### Storage cleanup (manual)

Old completed/failed job outputs and unreferenced uploads can be removed with an explicit CLI. **Dry-run is the default. Deletion with `--apply` is irreversible.**

```bash
# Preview what would be removed (default retention: 14 days)
python -m backend.cleanup

# Delete after review
python -m backend.cleanup --apply --retention-days 14
```

Cleanup only touches UUID directories under the configured upload and job-output roots. It never deletes `queued`/`running` jobs or their input videos, never follows symlinks out of those roots, and never touches evaluation datasets or model weights. There is no automatic scheduled deletion yet.

Jobs completed before browser packaging was required may still be `completed` without `playback.mp4` (legacy). New jobs require packaging to complete. Use `python -m backend.package_playback <JOB_ID>` for older jobs.

Optional environment overrides:

| Variable | Default | Meaning |
|---|---|---|
| `ROADVISION_UPLOAD_DIR` | `data/uploads` | Root directory for uploaded videos |
| `ROADVISION_MAX_UPLOAD_BYTES` | `104857600` (100 MB) | Maximum accepted upload size |
| `ROADVISION_API_DATA_DIR` | `data/api` | SQLite database and worker lock directory |
| `ROADVISION_JOB_OUTPUT_DIR` | `runs/jobs` | Processing output root |
| `ROADVISION_WORKER_POLL_SECONDS` | `2` | Idle poll interval |
| `ROADVISION_WORKER_JOB_TIMEOUT_SECONDS` | `3600` | Per-job subprocess timeout |
| `ROADVISION_WORKER_DEVICE` | _(empty)_ | Optional `--device` for the CLI (`cpu`, `mps`, or `cuda`) |
| `ROADVISION_FFMPEG_BIN` | `ffmpeg` | FFmpeg executable for H.264 packaging |
| `ROADVISION_FFPROBE_BIN` | `ffprobe` | ffprobe executable for playback validation |
| `ROADVISION_PACKAGING_TIMEOUT_SECONDS` | `600` | Max seconds for packaging or probing |
| `ROADVISION_RETENTION_DAYS` | `14` | Default age threshold for `backend.cleanup` |
| `ROADVISION_ADMIN_USERNAME` | _(required)_ | Single administrator username |
| `ROADVISION_ADMIN_PASSWORD_HASH` | _(required)_ | Argon2id hash from `python -m backend.hash_password` |
| `ROADVISION_SESSION_SECRET` | _(required)_ | ≥32-character random secret for signed cookies |
| `ROADVISION_SECURE_COOKIES` | `false` | Set `true` only behind real HTTPS |
| `ROADVISION_TRUSTED_ORIGINS` | localhost UI origins | CSRF Origin/Referer allow-list |
| `ROADVISION_TRUSTED_HOSTS` | _(empty)_ | Optional Host allow-list |
| `ROADVISION_ENABLE_DOCS` | `false` | Expose `/docs` / OpenAPI when true |
| `ROADVISION_SESSION_TTL_SECONDS` | `43200` | Session lifetime (12 hours) |
| `ROADVISION_MAX_ACTIVE_JOBS` | `2` | Cap on queued+running jobs |
| `ROADVISION_MAX_STORAGE_BYTES` | `5 GiB` | Cap across uploads + job outputs |
| `ROADVISION_LOGIN_RATE_LIMIT_ATTEMPTS` | `10` | Failed logins per client key / window |
| `ROADVISION_LOGIN_RATE_LIMIT_WINDOW_SECONDS` | `900` | Login rate-limit window |

Example:

```bash
export ROADVISION_ADMIN_USERNAME=admin
export ROADVISION_ADMIN_PASSWORD_HASH="$(python -m backend.hash_password --password 'choose-a-strong-password')"
export ROADVISION_SESSION_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
ROADVISION_MAX_UPLOAD_BYTES=52428800 python -m uvicorn backend.main:app --reload
ROADVISION_WORKER_DEVICE=cpu python -m backend.worker
```

## Security (private single-user demo)

**Threat model.** Milestone 8 hardens a **private portfolio demo** run by one administrator on localhost or a private network. It is **not** a multi-tenant SaaS and is **not** ready for public internet exposure without further review (TLS termination you control, host firewalling, monitoring, and Milestone-level cloud hardening).

**What we implemented**

- One admin account from environment variables. No registration, no OAuth, no user table of passwords (only an Argon2id hash in config).
- Server-side sessions in SQLite; signed **HttpOnly** `SameSite=Lax` session cookie; logout deletes the server row.
- CSRF defense: double-submit CSRF cookie + `X-CSRF-Token` header, plus Origin/Referer allow-list (`ROADVISION_TRUSTED_ORIGINS`). SameSite alone is not treated as enough.
- All upload/job/summary/artifact routes require authentication (HTTP 401 when anonymous). `/health` stays public and minimal.
- Login rate limits (SQLite-backed), active-job caps, and a total storage quota. Upload size limits remain.
- Nginx security headers, method limits on `/api/`, cookies forwarded for auth + Range video seeking. API does **not** trust arbitrary `X-Forwarded-*` to flip Secure cookies; set `ROADVISION_SECURE_COOKIES` explicitly for HTTPS.
- OpenAPI `/docs` off by default.

**Administrator setup**

```bash
python -m backend.hash_password          # interactive; prints Argon2id hash only
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Put the username, hash, and session secret in `.env` (Docker) or your shell env (local uvicorn). The API **refuses to start** if they are missing or the hash is not Argon2.

For Docker Compose, paste the hash **exactly** as printed (it starts with `$argon2id$`). Prefer single quotes:

```bash
ROADVISION_ADMIN_PASSWORD_HASH='$argon2id$v=19$m=65536,t=3,p=4$...'
```

Do **not** rewrite `$` as `$$`. The API service loads `.env` through Compose `env_file`, which passes the hash through literally. Mapping the hash with `${ROADVISION_ADMIN_PASSWORD_HASH}` in `docker-compose.yml` would re-interpolate `$argon2id` as an empty variable and corrupt the value.

Validate without printing secrets:

```bash
set -a && source .env && set +a
python -m backend.check_auth_config
```

**Sessions.** Default TTL is 12 hours (`ROADVISION_SESSION_TTL_SECONDS`). Refresh restores the session via `GET /api/auth/session` (cookie). Tokens are never stored in `localStorage`.

**Retention.** Uploads and outputs live in managed UUID directories / Docker volumes until you run `python -m backend.cleanup` (dry-run by default). Cleanup cannot leave those roots or follow symlinks out.

**Known limitations.** No account recovery UI; single shared admin; CSRF allow-list must include every UI origin you use; login rate limits are per hashed client address in SQLite (fine for one host, not a global CDN). Public HTTPS needs a hostname (see [Azure deployment](docs/DEPLOYMENT_AZURE.md)); prefer SSH tunnel until TLS is configured. Do **not** expose HTTP-only auth to the open internet.

## Testing

```bash
python -m pytest tests -q
python -m roadvision --help

cd frontend
npm test
npm run typecheck
npm run build
```

Pushes to `main` and pull requests run `python -m pytest tests -q` on Ubuntu with Python 3.12. The job installs `requirements.txt`. It does not download model weights or the reference video. Tests that need those local files skip.

Passing tests check the implemented behavior. They do not certify driving performance.

## Limitations

![RoadVision lane-association limitation](assets/limitations.png)

Vehicles outside the usable lane-geometry region remain `UNKNOWN` instead of being assigned a guessed lane.

- Lane coverage is limited, so `UNKNOWN` is common. Dashes, occlusion, and nearby vehicles also disturb the classical fit.
- Tracks can gap or fragment. A repeated id is a tracker identity, not proof of one physical object.
- Image-space expansion does not establish that a vehicle is approaching. The inverse-expansion proxy is not a measured time to collision.
- There is no validated metric time-to-collision and no collision-warning function.
- The v1.0 manual review uses one recording and a small, partly prediction-informed annotation set.
- The 39-frame proxy metrics use model-assisted reference labels. They are not a verified benchmark.
- The local web stack is single-worker and single-host. Authentication is single-admin only; there is no automatic storage GC and no multi-worker queue. Browser playback requires FFmpeg packaging; legacy completed jobs may need `package_playback`.

## Roadmap

| Phase | State |
|---|---|
| v1.0 CLI, detection, tracking, lane, and approach events | Implemented |
| Phase 0, profiling and experimental Core ML | Recorded |
| Phases 1.1–1.4, dataset and annotation infrastructure | Frozen dataset in place |
| Phase 1.5, evaluation engineering | Engineering complete; human adjudication still open |
| Phase 2, model accuracy improvements | Deferred |
| Phase 3, web application | In progress — Milestone 9 Azure deployment prep (resources not provisioned until approved) |

Phase 3 is a local interface around `python -m roadvision run`. It will not change the perception algorithms and will not add a held-out test control. Details are in [Development history](docs/development_history.md). Azure steps: [Azure deployment](docs/DEPLOYMENT_AZURE.md).

## Repository

| Path | Contents |
|---|---|
| `roadvision/` | Application and CLI |
| `backend/` | FastAPI web API and worker |
| `frontend/` | React + TypeScript UI |
| `src/` | Lane, association, and motion algorithms |
| `configs/` | Application and tracker settings |
| `scripts/` | Reproducible experiments |
| `scripts/legacy/` | Superseded experiments, kept for reference |
| `tests/` | Automated validation |
| `docs/` | Technical notes, development history, and [Azure deployment](docs/DEPLOYMENT_AZURE.md) |
| `deploy/azure/` | Gated Azure VM scripts (no resources created until you approve) |
| `evaluation/` | Annotation protocol, frozen dataset manifests, metrics, and the 39-frame subset |
| `data/`, `runs/` | Local video, frames, weights, and generated outputs. Not part of Git |

`python -m roadvision` is the application. The older reproduction scripts stay in `scripts/`. See [scripts/legacy/README.md](scripts/legacy/README.md).

## License

RoadVision's original source code is licensed under the GNU Affero General Public License, version 3 only. The complete text is in [LICENSE](LICENSE). This grant does not add the “or any later version” option.

RoadVision does not own or license Ultralytics, YOLO11n, or the tracker it calls. Those terms are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
