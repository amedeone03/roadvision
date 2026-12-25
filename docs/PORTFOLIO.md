# RoadVision — portfolio & CV kit

Target roles: **ML Engineer**, **Data Engineer**, **MLOps Engineer**, **Applied AI**.

## Elevator pitch (one line)

RoadVision turns YOLO11n + ByteTrack dashcam analysis into an authenticated async job system with H.264 playback, Docker packaging, CI, and a verified CPU-only Azure deployment — with explicit evaluation boundaries.

## GitHub repository description (about 350 chars max)

```text
Experimental dashcam ML app: YOLO11n + ByteTrack, lane association, approach-evidence episodes, FastAPI/React jobs, Docker Compose, CI, Azure VM (CPU). Portfolio demo — not validated ADAS.
```

## Short project description (2–3 sentences)

RoadVision is an experimental dashcam analysis system that runs object detection, multi-object tracking, classical lane association, and image-space approach-evidence episodes in a single pass. A FastAPI + React application turns that CLI pipeline into authenticated async jobs with browser playback, artifact downloads, Docker Compose packaging, CI, and a verified Azure Linux VM deployment. The project emphasizes reliable ML application engineering and honest evaluation limits rather than unverified accuracy claims.

## CV bullet points

- Built an end-to-end video ML application (YOLO11n, ByteTrack, classical lane association, image-space evidence episodes) producing annotated video, CSVs, and metadata in one pass.
- Designed a FastAPI/SQLite async job platform with a locked CPU worker, process timeouts, crash recovery, FFmpeg H.264 packaging, authenticated HTTP Range streaming, CSRF, rate limits, and storage quotas.
- Packaged three Compose services and verified Azure `Standard_B2s_v2` CPU deployment: **25.79 s** analysis / **6.98 fps** on a 180-frame 1080p clip (~46 s end-to-end), with SSH-tunnel access and deallocate-friendly ops.

## 30-second interview explanation

“RoadVision is a portfolio ML system for dashcam video. I wrap YOLO11n and ByteTrack with lane association and experimental approach-evidence logic, then run that CLI from a background worker behind FastAPI so uploads stay responsive. The React UI only talks to the API — it never runs the model. I containerized frontend, API, and worker, added admin auth with CSRF and quotas, and verified the same stack on an Azure B-series VM over an SSH tunnel. The cloud number I quote is one short 1080p clip at about seven frames per second on CPU — not real-time and not a claim of validated driving-safety performance.”

## Three architectural tradeoffs to discuss

1. **API vs worker** — keep inference out of the request path; accept single-host flock locking instead of Redis/Celery for a portfolio demo.
2. **One encode, two names** — the worker pipes frames straight into FFmpeg, so `annotated.mp4` is already H.264 and `playback.mp4` is a link to it. That saves a second encode, but the downloaded video is more compressed than the old mp4v file.
3. **Evaluation honesty** — ship metric tooling and a frozen dataset plan, but refuse to advertise proxy/model-assisted scores as held-out accuracy until adjudication exists.

## Verified technologies

Python 3.12 · PyTorch · Ultralytics YOLO11n · ByteTrack · OpenCV · FastAPI · SQLite · FFmpeg · React · TypeScript · Vite · Nginx · Docker Compose · Azure VMs · pytest · Vitest · GitHub Actions

## Key limitations (say these)

- Not validated ADAS / collision warning
- No independently verified held-out mAP / IDF1 / HOTA to quote as model performance
- Single-worker, single-admin, CPU-oriented cloud demo
- Burstable Azure SKU is far from real-time 1080p

## Documentation map

| Doc | Use |
|---|---|
| [../README.md](../README.md) | Visual overview + demo |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Sync vs async design |
| [AZURE_PERFORMANCE.md](AZURE_PERFORMANCE.md) | Measured cloud run |
| [EVALUATION_STATUS.md](EVALUATION_STATUS.md) | What is / is not verified |
| [DEMO.md](DEMO.md) | Media capture notes |
| [GITHUB_RELEASE_v2.0.0.md](GITHUB_RELEASE_v2.0.0.md) | Release notes draft |
| [../assets/portfolio/](../assets/portfolio/) | Screenshots + walkthrough |
