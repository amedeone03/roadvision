# Evaluation status

RoadVision separates **operational tests** (API, worker, auth, Docker, CI) from **scientific model evaluation** (detection/tracking/lane accuracy on held-out labels).

## What exists

- Frozen independent evaluation dataset preparation (`independent-0.1.0-freeze-1` manifests and protocols under `evaluation/`)
- Annotation and quality-control tooling (CVAT workflows, QC scripts)
- Metric calculation infrastructure for a development subset
- Detection and tracking scores on the public Argoverse-HD validation set, with metrics that match TrackEval ([argoverse_hd.md](../evaluation/argoverse_hd.md)). At IoU 0.50, the v2.1 model scores: vehicles HOTA 0.427, precision 0.928 and recall 0.390, people HOTA 0.231, precision 0.859 and recall 0.177. The current default scores: vehicles HOTA 0.538, precision 0.943 and recall 0.568, people HOTA 0.369, precision 0.835 and recall 0.384, not repeated with TrackEval
- Model-assisted development evaluation and proxy diagnostics
- Exploratory Phase 7 audit notes on a small manually reviewed set ([phase7_evaluation.md](research/phase7_evaluation.md), [phase8_integration.md](research/phase8_integration.md))

## What is not complete

- Independent annotation/adjudication on the development subset was **not fully completed**
- Accuracy on the project's own held-out recordings has **not** been established. The Argoverse-HD scores cover 24 drives in two US cities, not those recordings
- Lane and approach-evidence accuracy has **not** been measured on any independent labels
- Scoring gates that require adjudication files remain closed (`score_development_subset.py` exits without approvals)

Until adjudication artifacts such as `evaluation/development_subset_approvals.csv` and `evaluation/development_subset_adjudicated.csv` exist, treat every accuracy-looking table except the Argoverse-HD results as **engineering or proxy output**, not a published benchmark.

## Proxy metrics policy

Development proxy metrics (including precision/recall/F1 and any mAP50–95, IDF1, or HOTA-style columns in `evaluation/development_*` files) use **model-assisted** or otherwise non-adjudicated reference labels.

**Do not report those figures as verified model performance** on a CV, README badge, or release headline.

Phase 1.5 detail: [../evaluation/phase_1_5_status.md](../evaluation/phase_1_5_status.md).

## Approach-evidence episodes

Completed events in `events.csv` are **image-space approach-evidence episodes**: algorithmic patterns derived from box scale growth and related heuristics.

They are **not**:

- validated collision warnings
- validated near-miss detections
- physical time-to-collision (TTC) estimates
- distance or speed measurements in world coordinates

## Operational vs scientific checks

| Kind | Examples | Says about driving safety? |
|---|---|---|
| Operational | pytest, Vitest, auth 401/CSRF, Docker health, Azure job completed, Range 206 | No |
| Scientific | IDF1 and HOTA on Argoverse-HD (measured); scores on the project's held-out recordings and adjudicated lane accuracy (not yet) | No. They describe perception quality on the scored recordings only |

CI also compares the detector settings with their [recorded scores](../evaluation/experiments/README.md) and the models' output with a recorded one. It does not measure accuracy: the dataset is not on GitHub.

Passing CI means the software behaves as implemented. It does **not** certify perception quality for vehicles.
