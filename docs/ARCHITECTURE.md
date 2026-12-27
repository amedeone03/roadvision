# RoadVision architecture

This document describes the v2 web application architecture. Perception algorithms still run through the existing `python -m roadvision run` CLI; the web stack orchestrates jobs around that CLI.

Recruiter-friendly static diagram: [`assets/portfolio/architecture-overview.svg`](../assets/portfolio/architecture-overview.svg).

## High-level diagram

```mermaid
flowchart TB
  subgraph Client["Client"]
    Browser["User browser<br/>React SPA"]
  end

  subgraph Edge["Edge / reverse proxy"]
    Nginx["Nginx<br/>static React build<br/>proxy /api and /health"]
  end

  subgraph Sync["Synchronous API path"]
    API["FastAPI / Uvicorn<br/>auth · CSRF · quotas<br/>upload · job CRUD<br/>artifact streaming"]
    SQLite[("SQLite<br/>jobs · sessions · rate limits<br/>api_data volume")]
    Uploads[("uploads_data volume<br/>UUID / video.mp4")]
  end

  subgraph Async["Asynchronous processing path"]
    Worker["backend.worker<br/>flock lock · poll · timeouts"]
    CLI["RoadVision CLI<br/>YOLO11s + ByteTrack<br/>lane · association · evidence"]
    FFmpeg["Browser packaging<br/>checks H.264 / yuv420p<br/>encodes only older mp4v files"]
    Jobs[("jobs_data volume<br/>annotated.mp4 · CSVs · metadata.json<br/>playback.mp4")]
    Models[("models_data volume<br/>yolo11s.pt")]
  end

  Browser -->|"localhost or SSH tunnel"| Nginx
  Nginx -->|"HTTP"| API
  API <-->|"read/write job rows"| SQLite
  API -->|"store upload"| Uploads
  API -->|"Range 206 / download 200<br/>authenticated"| Jobs

  Worker <-->|"claim queued → running"| SQLite
  Worker -->|"read input"| Uploads
  Worker -->|"invoke"| CLI
  CLI -->|"weights"| Models
  CLI -->|"analysis artifacts"| Jobs
  Worker -->|"package"| FFmpeg
  FFmpeg -->|"playback.mp4"| Jobs
```

## Docker services

| Service | Image role | Host ports | Auth boundary |
|---|---|---|---|
| `frontend` | Nginx + React | `127.0.0.1:${ROADVISION_PORT:-8080}` only | Serves UI; forwards cookies to API |
| `api` | FastAPI | none (Compose network) | Enforces session + CSRF on `/api/*` except public `/health` and login/csrf helpers |
| `worker` | Own image: backend + RoadVision CLI + FFmpeg | none | No HTTP; processes jobs only |

`ROADVISION_DETECTOR` selects the model: `small-960` (YOLO11s at 960 pixels, the default) or `nano-640` (YOLO11n at 640, faster, the default on Azure). The worker image checks the SHA-256 of the selected file on every start and refuses a download that does not match. While it runs, the worker updates `worker.heartbeat` in `api_data`. Its health check fails when that file is older than 30 seconds. Docker reports an unhealthy container but does not restart it.

The React frontend does **not** run YOLO, OpenCV inference, or FFmpeg. Those run only in the worker (and CLI).

## Data flow

1. **Login (sync)** — browser obtains CSRF token, posts credentials, receives HttpOnly session cookie.
2. **Upload (sync)** — authenticated multipart upload to `data/uploads/<video_id>/video.mp4` (Compose: `uploads_data`).
3. **Create job (sync)** — insert `queued` row in SQLite (`api_data`).
4. **Process (async)** — worker exclusive-locks `worker.lock`, claims job, runs CLI into `runs/jobs/<job_id>/` (`jobs_data`), then packages `playback.mp4`. The CLI pipes frames to FFmpeg, so `annotated.mp4` is already H.264 and `playback.mp4` is a hard link to it. If a one-frame test encode fails first, the CLI writes mp4v and packaging encodes it.
5. **Complete (async → sync visible)** — job marked `completed` only after packaging validation; UI polls and then streams playback with HTTP Range.
   `GET /api/jobs/<job_id>/events` turns `events.csv` frame numbers into video times for the timeline and episode list. It reads saved files only, and leaves out the time-based proxy value.
6. **Failure** — timeouts, crashes, or packaging errors mark `failed`; analysis artifacts may remain on disk; incomplete playback files are removed.
7. **Retry packaging** — if all four analysis files are complete, they stay downloadable and `POST /api/jobs/<job_id>/repackage` queues the job again. The worker then only packages it; inference does not run.

## Authentication boundary

- Unauthenticated clients receive **401** on upload/job/summary/events/artifact routes.
- `/health` remains public and minimal.
- CSRF: `X-CSRF-Token` + `ROADVISION_TRUSTED_ORIGINS`. The token is derived from the session, so all tabs share it; before login it is a double-submit cookie.
- OpenAPI `/docs` is disabled unless `ROADVISION_ENABLE_DOCS=true`.

## What this architecture is not

- Not a distributed queue (no Redis/RabbitMQ/Kubernetes).
- Not multi-worker horizontal scale (one flock holder).
- Not GPU inference on the verified Azure VM (CPU-only).
- Not a public multi-tenant SaaS.
