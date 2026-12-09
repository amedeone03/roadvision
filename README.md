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

The FastAPI backend accepts uploads and creates jobs. A separate worker runs the existing RoadVision CLI. The React frontend uploads a video, starts analysis, and polls job status.

Requires **Node.js 20+** (Node 22 is fine) for the frontend.

### Three-terminal workflow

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

A successful upload returns HTTP 201 with `video_id`, the original `filename`, `size_bytes`, and `status: uploaded`. Files are stored under `data/uploads/<video_id>/video.mp4`. That directory is gitignored. The client filename is never used as a filesystem path.

A new job returns HTTP 202 with `status: queued`. The worker claims it, runs:

```bash
python -m roadvision run --input data/uploads/<video_id>/video.mp4 --output runs/jobs/<job_id>
```

and writes `annotated.mp4`, `observations.csv`, `events.csv`, and `metadata.json` under `runs/jobs/<job_id>/`. Job metadata lives in the gitignored SQLite file `data/api/jobs.sqlite`. API responses list artifact names only; they never include absolute server paths. Artifact download and annotated playback are not implemented yet (Milestone 5).

Job states: `queued` → `running` → `completed` or `failed`.

If the worker process crashes while a job is `running`, the next worker startup marks that job `failed` with `worker interrupted before completion`. Jobs that were only `queued` remain queued and survive API restarts. Run a single worker per database; a second worker refuses to start while the lock file `data/api/worker.lock` points at a live process.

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

Example:

```bash
ROADVISION_MAX_UPLOAD_BYTES=52428800 python -m uvicorn backend.main:app --reload
ROADVISION_WORKER_DEVICE=cpu python -m backend.worker
```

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

## Roadmap

| Phase | State |
|---|---|
| v1.0 CLI, detection, tracking, lane, and approach events | Implemented |
| Phase 0, profiling and experimental Core ML | Recorded |
| Phases 1.1–1.4, dataset and annotation infrastructure | Frozen dataset in place |
| Phase 1.5, evaluation engineering | Engineering complete; human adjudication still open |
| Phase 2, model accuracy improvements | Deferred |
| Phase 3, web application | In progress — Milestone 4 React frontend |

Phase 3 is a local interface around `python -m roadvision run`. It will not change the perception algorithms and will not add a held-out test control. Details are in [Development history](docs/development_history.md).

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
| `docs/` | Technical notes and the development history |
| `evaluation/` | Annotation protocol, frozen dataset manifests, metrics, and the 39-frame subset |
| `data/`, `runs/` | Local video, frames, weights, and generated outputs. Not part of Git |

`python -m roadvision` is the application. The older reproduction scripts stay in `scripts/`. See [scripts/legacy/README.md](scripts/legacy/README.md).

## License

RoadVision's original source code is licensed under the GNU Affero General Public License, version 3 only. The complete text is in [LICENSE](LICENSE). This grant does not add the “or any later version” option.

RoadVision does not own or license Ultralytics, YOLO11n, or the tracker it calls. Those terms are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
