# RoadVision — portfolio notes

Target roles: ML Engineering, Data Engineering, Applied AI, MLOps.

## Short project description (2–3 sentences)

RoadVision is an experimental dashcam analysis system that runs YOLO11n detection, ByteTrack tracking, classical lane association, and image-space approach-evidence episodes in a single pass. A FastAPI + React application turns that CLI pipeline into authenticated async jobs with H.264 playback, artifact downloads, Docker Compose packaging, CI, and a verified CPU-only deployment on an Azure Linux VM. The project emphasizes reliable ML application engineering and clear evaluation boundaries rather than unverified accuracy claims.

## CV bullet points

- Built an end-to-end video ML application: Ultralytics YOLO11n + ByteTrack, classical lane association, and image-space evidence episodes producing `annotated.mp4`, CSVs, and metadata in one pass.
- Designed a FastAPI/SQLite async job system with a locked background worker, process timeouts, crash recovery, FFmpeg H.264 packaging, authenticated Range streaming, CSRF, rate limits, and storage quotas.
- Packaged the stack with Docker Compose and verified deployment on Azure `Standard_B2s_v2` (CPU-only): ~25.8 s analysis / ~7 fps on a 6 s 1080p clip, with SSH-tunnel access and deallocate-friendly ops.

## Technology stack

Python 3.12, PyTorch, Ultralytics, OpenCV, FastAPI, SQLite, FFmpeg, React, TypeScript, Vite, Nginx, Docker Compose, Azure VMs, pytest, Vitest, GitHub Actions.

## Architectural decisions worth discussing

- Why split API and worker instead of running inference inside the request path
- Why flock + SQLite is enough for a single-host portfolio demo (and when it would not be)
- Why browser playback needs a separate H.264 package from OpenCV output
- How CSRF + Origin allow-lists interact with SSH tunnels on non-default ports
- How to document proxy metrics without implying held-out accuracy

## Interview topics

- YOLO/ByteTrack integration and class filtering choices
- Classical lane geometry failure modes (`UNKNOWN`, occlusion, dashes)
- Difference between image-space scale growth and physical TTC
- Job state machine, packaging failure behaviour, and cleanup safety
- Azure for Students constraints: SKU availability, burstable CPU, deallocate vs disk/IP cost
- Evaluation protocol design vs incomplete adjudication

## Key limitations (say these out loud)

- Not a validated ADAS / collision-warning system
- No verified held-out mAP/IDF1/HOTA to quote as model performance
- Single-worker, single-admin, CPU-oriented demo on Azure
- Burstable VM throughput is far from real-time 1080p

## Documentation map

| Doc | Why open it |
|---|---|
| [../README.md](../README.md) | Product overview and quick start |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Sync vs async paths |
| [AZURE_PERFORMANCE.md](AZURE_PERFORMANCE.md) | Measured cloud run |
| [EVALUATION_STATUS.md](EVALUATION_STATUS.md) | What is / is not verified |
| [DEPLOYMENT_AZURE.md](DEPLOYMENT_AZURE.md) | Cloud ops |
| [DEMO.md](DEMO.md) | Demo recording checklist |
| [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md) | v2.0.0 publish steps |
| [../evaluation/phase_1_5_status.md](../evaluation/phase_1_5_status.md) | Evaluation engineering status |
