# Phase 1.5 status

Phase 1.5 engineering for the 39-frame development subset is complete. The independent benchmark is not. No frame has an adjudicated label, so none of the numbers below is verified accuracy.

The dataset freeze `independent-0.1.0-freeze-1` was not modified. Production perception code was not modified. The held-out recordings `rv-seq-01` and `rv-seq-02` were not used.

## Finished engineering

- Person A is complete on CVAT tasks 11 and 13: 24 detection frames, 15 tracking frames, required attributes filled, 39 exhaustive-scan tags. The boxes remain `model_assisted_pending`.
- An automated second pass from YOLOv8m (`/Users/ameboz/.cvat-local/weights/yolov8m.pt`, SHA-256 `5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5`, Ultralytics 8.4.193) is in tasks 12 and 14. Confidence 0.35, classes person, bicycle, car, motorcycle, bus, and truck, minimum side 16 px, device `mps`. Tracking uses Ultralytics' own `bytetrack.yaml`, not RoadVision's tracker. Provenance: `evaluation/development_subset_automated_second_pass.json`.
- The second pass did not read Person A's boxes or RoadVision's predictions. Every box is `source=auto` and `label_origin=automated_second_pass`. There is no reviewer id, no `exhaustive_scan` tag, and no adjudication.
- Lane is `UNDETERMINABLE` on all 162 boxes because this pass has no independent lane evidence. Horizontal position was not used. Six occlusions, 10 truncations, and 84 difficulties stay unset.
- The automated comparison is `evaluation/development_subset_automated_comparison.json`. Agreement is not independent verification. The human comparison command still refuses this pass because the frames have no exhaustive scan.
- RoadVision was run on the 39 development frames with `configs/roadvision.yaml`. Proxy metrics are in `evaluation/development_proxy_metrics.json` and the proxy section of `evaluation/development_evaluation_report.md`. `score_development_subset.py` still stops because the approval files do not exist.
- The empty CVAT state is in `data/evaluation/prepared/development_subset/backups/task12_before_automated_second_pass_20261130T131131Z.json` and the matching task 14 file. Restore those files before a human first pass.

## Automated comparison

| Difference | Count |
|---|---:|
| Agreements, not verified | 16 |
| Disagreements | 146 |
| Person A objects missing from the second pass | 0 |
| Objects only in the second pass | 7 |
| Loose boxes | 1 |
| Class | 0 |
| Lane | 102 |
| Occlusion | 7 |
| Truncation | 4 |
| Difficulty | 77 |
| Tracking identity | 0 |

All 102 lane differences are Person A's `IN_LANE` or `OUT_LANE` against the second pass's `UNDETERMINABLE`. The seven extra boxes are on `rv-seq-05` detection source frames 40, 225, 506, 616, 801, and 1001. `rv-seq-04` is empty in both passes.

## Proxy metrics

**MODEL-ASSISTED PROXY METRICS — NOT VERIFIED GROUND TRUTH**

| Recording | Precision | Recall | F1 | mAP50–95 | IDF1 | mean HOTA |
|---|---:|---:|---:|---:|---:|---:|
| detection rv-seq-03 | 1.000 | 0.429 | 0.600 | 0.384 | — | — |
| detection rv-seq-04 | — | — | — | — | — | — |
| detection rv-seq-05 | 0.842 | 0.653 | 0.736 | 0.268 | — | — |
| detection rv-seq-06 | 0.909 | 0.500 | 0.645 | 0.707 | — | — |
| tracking rv-seq-05 | 1.000 | 0.949 | 0.974 | 0.796 | 0.974 | 0.891 |

Tracking switches and fragmentations are 0. Lane definite coverage is 0 except detection `rv-seq-06`, where it is 0.111. These numbers are not validated accuracy: the reference was produced with model assistance, the second pass is another model, and RoadVision's lane output is mostly `UNKNOWN`.

## Still required for a verified benchmark

A different person restores the empty jobs, draws without seeing either model pass, and then adjudicates the disagreements. Until `evaluation/development_subset_approvals.csv` and `evaluation/development_subset_adjudicated.csv` exist, scoring stays closed. The held-out test stays closed after that until the verified development run is accepted.

## Next milestone: web application

Phase 1.5 does not have a web application. The next implementation milestone is a local UI around the existing `python -m roadvision run` command:

- Choose a driving video and an output directory, then run the current configuration without changing detector, tracker, or lane code.
- Play the annotated video and inspect `observations.csv` and the approach-evidence episodes. Episodes remain algorithmic image-space evidence, not collision warnings.
- Show the 39-frame proxy tables and the verified tables on separate screens. The verified screen stays empty until adjudication exists.
- Do not add a control that runs the held-out recordings.

## Tests

`tests/test_phase15_metrics.py`, `tests/test_phase15_qc.py`, `tests/test_phase15_integration.py`, `tests/test_development_subset.py`, `tests/test_person_b_review.py`, and `tests/test_automated_second_pass.py`: 42 passed. `freeze_issues()` returned no issues. `score_development_subset.py` exits 2.
