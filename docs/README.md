# Documentation

## Use and run

| Document | Contents |
|---|---|
| [Development](DEVELOPMENT.md) | Run the web app without Docker, tests, lint, container test |
| [Architecture](ARCHITECTURE.md) | Services, data flow, authentication boundary |
| [Azure deployment](DEPLOYMENT_AZURE.md) | One Linux VM behind an SSH tunnel |
| [Optional Core ML backend](optional_coreml_backend.md) | Faster experimental path on Apple Silicon |

## Results

| Document | Contents | How far to trust it |
|---|---|---|
| [Argoverse-HD evaluation](../evaluation/argoverse_hd.md) | Detection and tracking on 24 public city drives | Independent labels; metrics agree with TrackEval |
| [Recorded experiments](../evaluation/experiments/README.md) | Settings, versions and scores of every complete Argoverse-HD run, and what GitHub checks | Copied from the runs by a script |
| [Speed benchmark](BENCHMARK.md) | Pipeline and web job speed on an Apple M4 | Five runs per setup, raw data included |
| [Azure performance](AZURE_PERFORMANCE.md) | One short clip on a CPU-only VM | Single run |
| [Evaluation status](EVALUATION_STATUS.md) | What is and is not verified about accuracy | Read this before quoting any accuracy figure |
| [Evaluation design](../evaluation/README.md) | The project’s own dataset, annotation protocol and metrics | Design; its held-out recordings are not scored |

## Project history

- [Development history](development_history.md) summarizes each phase.
- [Technical assessment and v2.1 roadmap](V2.1_ROADMAP.md) lists the findings and the current milestones.
- [v2.2.0 release notes](GITHUB_RELEASE_v2.2.0.md)
- [v2.1.0 release notes](GITHUB_RELEASE_v2.1.0.md)
- [v2.0.0 release notes](GITHUB_RELEASE_v2.0.0.md)

### Research notes

The notes in [`research/`](research/) record experiments as they were run, mostly on one 1,728-frame drive. Their accuracy figures are exploratory, and later documents replace some of their speed figures.

| Phase | Notes |
|---|---|
| Tracking | [Tracker comparison and tuning](research/tracking_experiments.md) |
| 4. Lane association | [Vehicle-to-lane association](research/association_experiments.md) |
| 5. Motion | [Distance and relative motion](research/phase5_motion_estimation.md) |
| 6. Approach evidence | [Lane-aware approach evidence](research/phase6_risk_assessment.md) |
| 7. Exploratory audit | [Evaluation and robustness](research/phase7_evaluation.md) |
| 8. Integration | [Single-command pipeline and regression check](research/phase8_integration.md) |
| Performance | [Baseline](research/performance_baseline.md) · [Inference diagnostics](research/inference_diagnostics.md) · [ONNX Runtime](research/onnx_benchmark.md) · [Core ML provider](research/coreml_provider_benchmark.md) · [Core ML, full video](research/coreml_full_validation.md) |

## Presentation

[Demo and screenshots](DEMO.md)
