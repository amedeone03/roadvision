## Summary

RoadVision v2.0 turns the v1 CLI perception pipeline into an authenticated web application with asynchronous jobs, H.264 browser playback, Docker Compose packaging, CI, and a verified CPU-only deployment on Microsoft Azure.

## What's new since v1.0.0

### Web UI and video workflow

- React + TypeScript UI: admin login, MP4 upload, job status, annotated playback, summary metrics, artifact downloads
- FastAPI upload/job/summary/artifact APIs with authenticated streaming

### Backend and worker

- SQLite job store (`queued` → `running` → `completed` / `failed`)
- Background worker with exclusive lock, interrupted-job recovery, and process timeouts
- FFmpeg packaging of browser-compatible `playback.mp4` (H.264 / yuv420p) with HTTP Range seeking

### Docker and Azure

- Compose services: `frontend`, `api`, `worker` + persistent volumes
- Verified on Azure `Standard_B2s_v2` (Ubuntu 24.04 x64, CPU-only YOLO11n), SSH-tunnel access

### Security (private single-admin demo)

- Argon2id admin hash, HttpOnly sessions, CSRF Origin allow-list, login rate limits, job/storage quotas
- Localhost-bound UI publish mode by default

### Tests and measured cloud performance

- Milestone 10 verification: **392** Python tests, **9** frontend tests
- One Azure short-clip measurement: 180×1080p frames → **25.79 s** analysis (**6.98 fps**), ~**46 s** end-to-end including packaging; H.264 + HTTP 206 + browser seek verified
- Details: `docs/AZURE_PERFORMANCE.md`

## Explicitly not claimed

- Distributed queues / Kubernetes / multi-worker scale-out
- GPU inference on the verified Azure VM
- Production multi-tenant SaaS
- Independently verified detection/tracking accuracy (mAP, IDF1, HOTA, …)
- Validated collision warnings, near-miss detection, or physical TTC

## Docs

- README demo & screenshots: `assets/portfolio/`
- Architecture: `docs/ARCHITECTURE.md`
- Evaluation status: `docs/EVALUATION_STATUS.md`
- Portfolio/CV kit: `docs/PORTFOLIO.md`

## Upgrade notes

- Requires `ROADVISION_ADMIN_USERNAME`, `ROADVISION_ADMIN_PASSWORD_HASH`, `ROADVISION_SESSION_SECRET`
- Worker needs FFmpeg for `playback.mp4`
- Legacy jobs: `python -m backend.package_playback <JOB_ID>`
