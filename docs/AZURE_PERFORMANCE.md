# Verified Azure performance (Milestone 9)

One measured short-video run on the deployed Docker stack. **Not** a statistically representative benchmark and **not** real-time inference.

## Infrastructure

| Item | Value |
|---|---|
| Cloud | Microsoft Azure |
| VM size | `Standard_B2s_v2` (2 vCPU, 8 GiB, burstable) |
| OS | Linux x64 / Ubuntu 24.04 |
| Region | Sweden Central |
| Inference | CPU-only |
| Model | YOLO11n with PyTorch (Ultralytics) |
| Access | SSH tunnel to `127.0.0.1:8080` (no public app ports) |
| Stack | Docker Compose: `frontend`, `api`, `worker` |

## Test workload

| Item | Value |
|---|---|
| Frames | 180 |
| Resolution | 1920 × 1080 |
| Source FPS | 29.97 |
| Input duration | ≈ 6.006 seconds |

## Measured results

| Metric | Result |
|---|---|
| RoadVision analysis (`timing.elapsed_seconds`) | **25.79 s** |
| Effective analysis throughput | **6.98 fps** |
| Upload → job completed (includes FFmpeg packaging) | **≈ 46 s** wall clock |
| Worker memory observed during run | **≈ 929 MiB** |
| Job output directory size | **≈ 20 MiB** |
| Playback codec | H.264 / yuv420p confirmed |
| Authenticated HTTP Range | **206** confirmed |
| Browser playback and seeking | verified |

## Interpretation

- Throughput (~7 fps) is far below the 29.97 fps source rate on this CPU SKU.
- B-series VMs are burstable; sustained full-CPU jobs may throttle after credits drain.
- Packaging and I/O add wall time beyond pure analysis seconds.
- Larger or longer videos will take longer and use more disk under `jobs_data`.

For local Apple Silicon profiling (separate machine, not Azure), see [performance_baseline.md](research/performance_baseline.md).
