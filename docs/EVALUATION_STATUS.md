# Evaluation status

RoadVision separates **operational tests** (API, worker, auth, Docker, CI) from **scientific model evaluation** (detection/tracking/lane accuracy on held-out labels).

## What exists

- Frozen independent evaluation dataset preparation (`independent-0.1.0-freeze-1` manifests and protocols under `evaluation/`)
- Annotation and quality-control tooling (CVAT workflows, QC scripts)
- Metric calculation infrastructure for a development subset
- An Argoverse-HD runner and scorer, with tracking metrics that match TrackEval on made-up tracks ([argoverse_hd.md](../evaluation/argoverse_hd.md)). RoadVision has not been scored on it yet
- Model-assisted development evaluation and proxy diagnostics
- Exploratory Phase 7 audit notes on a small manually reviewed set ([phase7_evaluation.md](phase7_evaluation.md), [phase8_integration.md](phase8_integration.md))

## What is not complete

- Independent annotation/adjudication on the development subset was **not fully completed**
- Verified held-out detection/tracking accuracy has **not** been established
- Scoring gates that require adjudication files remain closed (`score_development_subset.py` exits without approvals)

Until adjudication artifacts such as `evaluation/development_subset_approvals.csv` and `evaluation/development_subset_adjudicated.csv` exist, treat every accuracy-looking table as **engineering or proxy output**, not a published benchmark.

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
| Scientific | Held-out mAP, IDF1, HOTA, adjudicated lane accuracy | Only after independent verification (not yet) |

Passing CI means the software behaves as implemented. It does **not** certify perception quality for vehicles.
