# RoadVision v2.0.0

Release notes for tag `v2.0.0`. Prefer the paste-ready GitHub body in [GITHUB_RELEASE_v2.0.0.md](GITHUB_RELEASE_v2.0.0.md).

## Summary

RoadVision expands from the v1.0 CLI into an authenticated web application with asynchronous job processing, H.264 browser playback, Docker Compose packaging, CI-covered regression tests, and a verified CPU-only deployment on Microsoft Azure.

## Highlights since v1.0.0

### Web application and jobs

- React + TypeScript frontend for upload, job status, annotated playback, summary metrics, and artifact downloads
- FastAPI API for video upload, job lifecycle, summaries, and authenticated artifact streaming
- SQLite-backed job store with queued → running → completed/failed states
- Background worker with exclusive lock, interrupted-job recovery, and process timeouts
- FFmpeg packaging of browser-compatible `playback.mp4` (H.264 / yuv420p) with HTTP Range seeking

### Security (private single-user demo)

- Single administrator account via Argon2id password hash
- HttpOnly session cookies, CSRF defenses, login rate limits
- Active-job and storage quotas; OpenAPI docs off by default
- Localhost-bound Nginx frontend; no public app ports in the default Compose publish mode

### Packaging and cloud

- Docker Compose services: `frontend`, `api`, `worker` with persistent volumes
- Azure Linux VM verification on `Standard_B2s_v2` (Sweden Central, CPU-only)
- Measured short-clip Azure performance documented in `docs/AZURE_PERFORMANCE.md`

### Documentation and portfolio presentation

- README with real UI screenshots and walkthrough video under `assets/portfolio/`
- Architecture diagrams (Mermaid + SVG), evaluation status, portfolio CV kit, release notes

## Explicitly not claimed

- Distributed processing, Kubernetes, or multi-worker scale-out
- GPU inference on the verified Azure VM
- Production multi-tenant availability
- Independently verified detection/tracking/lane accuracy (mAP, IDF1, HOTA, etc.)
- Validated collision warnings, near-miss detection, or physical time-to-collision

## Upgrade notes

- v2 requires admin env vars (`ROADVISION_ADMIN_USERNAME`, `ROADVISION_ADMIN_PASSWORD_HASH`, `ROADVISION_SESSION_SECRET`) before the API starts
- New jobs need FFmpeg on the worker image/host for `playback.mp4`
- Legacy completed jobs without playback can use `python -m backend.package_playback <JOB_ID>`
