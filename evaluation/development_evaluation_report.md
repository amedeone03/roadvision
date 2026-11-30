# Development evaluation report

Report date: 2026-11-30. Verified scoring has not been run. The proxy section below is not ground truth.

Dataset freeze: `independent-0.1.0-freeze-1`. This file does not replace that freeze.

The development subset is `evaluation/development_subset_manifest.csv` (24 detection frames and 15 tracking frames). It is an interim engineering benchmark, not the independent test.

## Structural validation

| Check | Result |
|---|---|
| Freeze id and file hashes | Pass, from `evaluation/tools/annotation_qc.py` |
| Metric fixtures | Pass, `tests/test_phase15_metrics.py` |
| CVAT import through scoring on synthetic frames | Pass, `tests/test_phase15_integration.py` |
| Real subset schema validation | Person A tasks 11 and 13 have attributes and exhaustive tags. Origin remains `model_assisted_pending`. |
| Eligible real frames | 0 for verified scoring |

## Proxy diagnostics

Status: computed. These numbers are **MODEL-ASSISTED PROXY METRICS — NOT VERIFIED GROUND TRUTH**.

The reference is Person A's accepted annotations, still `model_assisted_pending`. Predictions are RoadVision's recorded configuration (`yolo11n.pt`, confidence 0.25, `configs/bytetrack_threshold.yaml`, device `mps`) on the 39 development frames only. The full tables are in `evaluation/development_proxy_metrics.json`. Verified scoring was not run.

| Recording | Precision | Recall | F1 | AP50 | mAP50–95 |
|---|---:|---:|---:|---|---:|
| detection rv-seq-03 | 1.000 | 0.429 | 0.600 | car 0.426 | 0.384 |
| detection rv-seq-04 | — | — | — | no reference objects | — |
| detection rv-seq-05 | 0.842 | 0.653 | 0.736 | car 0.626, truck 0.000 | 0.268 |
| detection rv-seq-06 | 0.909 | 0.500 | 0.645 | car 0.454, truck 1.000 | 0.707 |
| tracking rv-seq-05 | 1.000 | 0.949 | 0.974 | car 0.941 | 0.796 |

Tracking rv-seq-05, source frames 400–414: IDF1 0.974, identity switches 0, fragmentations 0, HOTA at IoU 0.50 is 0.956, mean HOTA 0.891.

Lane definite coverage is 0 on rv-seq-03, rv-seq-05 detection, and the tracking sequence because the matched predictions are `UNKNOWN`. On detection rv-seq-06, definite coverage is 0.111 and selective accuracy is 1.000 on that one definite prediction. `rv-seq-04` has no matched lane pairs.

These figures compare a model-assisted reference with the production model. They are not independently validated accuracy.

## Verified development metrics

Status: not eligible.

No frame in the development subset has an exhaustive adjudicated label, so every accuracy field is blank on purpose.

| Metric | Value |
|---|---|
| Precision | |
| Recall | |
| F1 | |
| AP50 | |
| mAP50–95 | |
| IDF1 | |
| HOTA | |
| Identity switches | |
| Fragmentations | |
| Lane definite coverage | |
| Lane selective accuracy | |

## Held-out test metrics

Status: not run.

Test recordings `rv-seq-01` and `rv-seq-02` are not in the development subset. No test inference was run. Do not fill this table from a train or validation run.

| Metric | Value |
|---|---|
| Precision | |
| Recall | |
| F1 | |
| AP50 | |
| mAP50–95 | |
| IDF1 | |
| HOTA | |
| Identity switches | |
| Fragmentations | |
| Lane definite coverage | |
| Lane selective accuracy | |
