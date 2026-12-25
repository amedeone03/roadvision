## Summary

RoadVision v2.1 measures the pipeline and makes the web app more reliable. It has its first accuracy scores against independent labels, web jobs that finish 1.25 to 1.29 times as fast with identical data files, and a CI test that runs the Docker containers from sign-in to playback.

RoadVision is experimental. It is not a collision-warning system and does not estimate physical time to collision.

## Accuracy

Detection and tracking were scored on Argoverse-HD: 24 city drives and 15,062 frames, with labels that nobody on this project drew. The model is the stock YOLO11n, and nothing was trained or tuned on these drives.

| Class | Precision | Recall | HOTA | IDF1 |
|---|---:|---:|---:|---:|
| Vehicles (car, bus, truck) | 0.928 | 0.390 | 0.427 | 0.492 |
| People | 0.859 | 0.177 | 0.231 | 0.269 |

- **Most boxes it reports are right, but it misses 61% of labeled vehicles.** It finds 87.0% of vehicles over 100 pixels tall and 1.0% of those up to 25 pixels.
- Precision and recall are at IoU 0.50 and the default 0.25 confidence. They are not average precision.
- The metric code agrees with TrackEval on every value compared. That check led to corrections in how identity switches, IDF1 and HOTA are computed.
- The drives come from two US cities, so the scores do not predict every camera or road.

[All classes, limits and commands](https://github.com/amedeone03/roadvision/blob/v2.1.0/evaluation/argoverse_hd.md)

## Speed

The pipeline no longer draws a lane overlay that was thrown away, and the worker encodes the annotated video once instead of twice, with a faster preset. Medians of five runs on a 25-second 1080p clip:

| Upload queued to result ready | Before | v2.1 | Gain |
|---|---:|---:|---:|
| Mac (Apple M4), GPU | 23.88 s | 19.14 s | 1.25 times |
| Linux container limited to 1.5 CPUs, same Mac | 82.18 s | 63.67 s | 1.29 times |

`observations.csv` and `events.csv` were identical before and after. The container had the Azure worker's CPU and memory limits but ran on the Mac, so this is not an Azure speed.

[Method, ranges and raw data](https://github.com/amedeone03/roadvision/blob/v2.1.0/docs/BENCHMARK.md)

## Web app

- A list of past jobs, and a page refresh keeps the open job.
- If only the video packaging fails, the analysis files can still be downloaded, and packaging can be retried without running inference again.
- A failed status check shows "Reconnecting" instead of a failed job.
- Several tabs can be used in one session, and a failed sign-out is reported.

## Reliability and security

- Stopping the worker also stops its analysis or FFmpeg process and marks the job failed. Before, the analysis could keep running.
- The worker checks the SHA-256 of `yolo11n.pt` before loading it, and its health check fails when the worker loop stalls.
- Signed-out and oversized uploads are refused without reading the whole request.
- Long errors keep their end, subprocess output is saved as `worker.log` in the job folder, and the worker logs how long each stage takes.
- Cleanup skips jobs that became active after it was planned.

## Development

- CI builds the Docker images and tests a job from sign-in to playback, a worker stopped during inference, a corrupted model file and a packaging retry. It also runs Ruff.
- New command-line option `--video-codec h264` writes a video that plays in browsers. The default is still `mp4v`.
- New repeatable speed benchmark, and tools to score Argoverse-HD.
- Rewritten README and documentation. Research notes moved to `docs/research/`.

## Upgrade notes

- **Rebuild the API, worker and frontend images together** with `docker compose up -d --build`. On Azure, use the command in the [deployment guide](https://github.com/amedeone03/roadvision/blob/v2.1.0/docs/DEPLOYMENT_AZURE.md). Existing jobs and uploads are kept.
- **Videos longer than 10 minutes are now rejected.** Change `ROADVISION_MAX_VIDEO_SECONDS` to raise the limit, or set it to 0 to turn it off.
- **A different `yolo11n.pt` in the worker's model volume is set aside** as `yolo11n.pt.rejected`, and the published file is downloaded.
- **`annotated.mp4` from the web app is now H.264** and more compressed than before. On the benchmark clip it takes 19 MB instead of 54 MB, with a small loss in quality (SSIM 0.988 against 0.991).
- Ports in `ROADVISION_TRUSTED_HOSTS` are now ignored, and `127.0.0.1` and `localhost` are always allowed once a list is set.

## Known limits

- v2.1 has not been deployed to Azure or measured there.
- Small and distant road users are mostly missed.
- Lane labels and approach-evidence episodes have no independent ground truth, so their accuracy is not measured. The episodes are not validated collision warnings.
- The web app is built for one administrator and one worker on one machine.

**Full changelog:** https://github.com/amedeone03/roadvision/compare/v2.0.0...v2.1.0
