# Scripts

The app does not import anything here. Run scripts from the repository root. Most need the reference drive (a video found online whose source is unknown, so it is not published) or earlier files under `runs/`. Neither is in Git, so a fresh clone can read them but not rerun them all. `benchmark_pipeline.py` and `build_demo.py` work with [public](../docs/BENCHMARK.md) [recordings](../docs/DEMO.md#footage).

## Speed

| Script | Purpose | Notes |
|---|---|---|
| `benchmark_pipeline.py` | Repeated benchmark of the pipeline and worker. Use this one for new measurements | [Benchmark](../docs/BENCHMARK.md) |
| `analyze_profiling.py` | Report from one profiled run | [Baseline](../docs/research/performance_baseline.md) |
| `benchmark_inference.py` | Time inside one tracking call | [Diagnostics](../docs/research/inference_diagnostics.md) |
| `benchmark_onnx.py` | PyTorch compared with ONNX Runtime on the CPU | [ONNX Runtime](../docs/research/onnx_benchmark.md) |
| `benchmark_coreml.py` | Core ML provider | [Core ML provider](../docs/research/coreml_provider_benchmark.md) |
| `validate_coreml_full.py` | Core ML on the full reference drive | [Full video](../docs/research/coreml_full_validation.md) |

## Public demo

| Script | Purpose |
|---|---|
| `build_demo.py` | Rebuilds the [public demo’s](../docs/DEMO.md#public-demo) saved results from a public recording |

## Regression

| Script | Purpose |
|---|---|
| `compare_full_pipeline.py` | Compares a pipeline run with the [Phase 6 output](../docs/research/phase8_integration.md) |

## Research phases

These produced the published phase results and stay at their original paths.

| Phase | Scripts |
|---|---|
| Integrated input for phase 5 | `run_integrated_video.py` |
| [5. Motion](../docs/research/phase5_motion_estimation.md) | `analyze_track_motion.py`, `analyze_distance_stability.py`, `evaluate_full_video_vp.py`, `evaluate_temporal_vp.py`, `evaluate_dynamic_distance.py`, `evaluate_relative_motion.py`, `evaluate_motion_reliability.py`, `evaluate_motion_smoothing.py`, `evaluate_robust_motion.py`, `build_phase5_output.py`, `validate_phase5_output.py` |
| [6. Approach evidence](../docs/research/phase6_risk_assessment.md) | `evaluate_approach.py`, `evaluate_time_to_contact.py`, `evaluate_lane_evidence.py`, `evaluate_event_stabilization.py`, `build_phase6_output.py`, `validate_phase6_output.py` |
| [7. Exploratory audit](../docs/research/phase7_evaluation.md) | `create_evaluation_dataset.py`, `annotate_evaluation_frames.py`, `evaluate_detection.py`, `review_detection_errors.py`, `evaluate_lane_association.py`, `evaluate_tracking_consistency.py`, `review_tracking_consistency.py`, `evaluate_approach_events.py`, `summarize_approach_evaluation.py`, `evaluate_event_sensitivity.py` |

[`legacy/`](legacy/README.md) holds earlier experiments that these replaced.
