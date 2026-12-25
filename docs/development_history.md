# Development history and roadmap

RoadVision is an experimental video-analysis system. None of the numbers below is a validated collision warning or an independently adjudicated benchmark.

The detailed notes stay in their original files. This page is the map.

## RoadVision v1.0

The application is `python -m roadvision run`. One pass over a driving video uses YOLO11n and ByteTrack, then the lane, association, and motion code in `src/`.

The implemented behavior is:

- Detection of person, bicycle, car, motorcycle, bus, and truck.
- ByteTrack identities from `configs/bytetrack_threshold.yaml`.
- Classical lane estimation with temporal filtering.
- Image-space approach observations and stabilized evidence events.
- `annotated.mp4`, `observations.csv`, `events.csv`, and `metadata.json`.

The published check is one 1,728-frame local recording. It produced 2,656 observations, 68 track ids, and 8 evidence episodes at about 34.94 frames/s on an Apple M4. Detection F1 on 20 reviewed frames was 83.87%. Those figures are an exploratory audit, not an independent benchmark. See [Phase 7](research/phase7_evaluation.md) and [Phase 8](research/phase8_integration.md).

## Phase 0 — Performance

Profiling and the experimental ONNX Runtime Core ML backend were added without changing detection, tracking, or event thresholds.

- The unprofiled PyTorch/MPS baseline is 34.94 frames/s on the reference video. The profile is in [the performance baseline](research/performance_baseline.md). Inference and tracking are about half of measured frame time. Lane detection is about a fifth.
- ONNX Runtime CPU and Core ML provider checks are in [the ONNX benchmark](research/onnx_benchmark.md) and [the provider benchmark](research/coreml_provider_benchmark.md).
- A paired full-video Core ML run reached about 43 frames/s against a fresh PyTorch/MPS run of about 37 frames/s. The numerical differences and the Apple-only requirements are in [the Core ML validation](research/coreml_full_validation.md) and [the backend note](optional_coreml_backend.md).
- The default remains PyTorch on MPS. Core ML needs a separate environment, a static FP32 ONNX file, and macOS. It does not fall back to PyTorch.

## Phases 1.1–1.4 — Evaluation infrastructure

The benchmark design is separate from the Phase 7 audit.

- The annotation protocol, label schema, and CVAT import and QC tools live in `evaluation/`.
- Six independent recordings were collected, attributed, and frozen as `independent-0.1.0-freeze-1`.
- The split is whole recordings. Detection frames are a deterministic sample with seed `20261122`. Tracking uses fixed 90-frame windows.
- Raw video, extracted frames, weights, and CVAT exports stay outside Git. Limits and licenses are in `evaluation/dataset_limitations.md` and `evaluation/final_sequences.md`.

## Phase 1.5 — Evaluation engineering

The engineering for a 39-frame development subset is complete. The independent evaluation is not.

- Detection, tracking, and lane metrics are in `evaluation/tools/metrics.py`, with QC in `evaluation/tools/annotation_qc.py`.
- The subset is 24 detection frames and the first 15 frames of the `rv-seq-05` tracking window. The manifest is `evaluation/development_subset_manifest.csv`.
- Person A completed attributes and exhaustive-scan tags on CVAT tasks 11 and 13. Those labels remain model-assisted.
- An automated YOLOv8m second pass is in tasks 12 and 14. It is not a human reviewer and not adjudication.
- Proxy diagnostics were computed from Person A's labels and a RoadVision run on those 39 frames. They are marked **MODEL-ASSISTED PROXY METRICS — NOT VERIFIED GROUND TRUTH** in `evaluation/development_proxy_metrics.json`.
- The verified scoring command still stops. No held-out recording was scored. No independently validated accuracy exists.

The status, comparison counts, and resume backups are in [the Phase 1.5 status](../evaluation/phase_1_5_status.md).

## Phase 2 — Model accuracy improvements

Deferred. Thresholds, the detector, and the lane fit stay as they are until a verified evaluation or a product requirement gives a reason to change them.

## Phase 3 — Web application

Implemented through Milestones 7–10: FastAPI + React authenticated demo, Docker Compose, security hardening, Azure VM verification, and portfolio documentation.

What shipped:

- Upload an MP4, create an async job, and run the existing `python -m roadvision run` configuration without changing perception algorithms.
- Play H.264 `playback.mp4` in the browser and download the four analysis artifacts.
- Keep evaluation proxy metrics and unfinished adjudication documented separately ([EVALUATION_STATUS.md](EVALUATION_STATUS.md)); the UI does not claim verified held-out accuracy.
- Do not expose a control that runs the held-out evaluation recordings.

Azure measurement notes: [AZURE_PERFORMANCE.md](AZURE_PERFORMANCE.md).

## v2.1 — Measured and trustworthy

All six milestones are merged; v2.1 is not released yet. They fixed worker shutdown and job recovery, added a [repeatable speed benchmark](BENCHMARK.md), container tests, a model checksum and a worker health check, made [web jobs faster](BENCHMARK.md#faster-web-jobs-25-december-2026), and produced the first [scores against independent labels](../evaluation/argoverse_hd.md). The [roadmap](V2.1_ROADMAP.md) has the details and what is still open.
