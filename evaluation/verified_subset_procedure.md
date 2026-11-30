# Verified development subset

This procedure covers the 39 frames in `evaluation/development_subset_manifest.csv`. It does not cover the frozen 720-frame benchmark, and it does not authorize a test-set run.

The subset is an interim engineering benchmark. A metric computed from it is not the independent test result.

## Selection

Detection uses the frozen sample already listed in `evaluation/annotation_task_frames.csv`. For each of `rv-seq-03`, `rv-seq-04`, `rv-seq-05`, and `rv-seq-06`, the source frames are sorted and positions 0, 10, 20, 30, 40, and 50 are kept. That is 24 frames. No detector score is an input.

Tracking keeps source frames 400 through 414 of `rv-seq-05`. That is the first 15 frames of the lowest-numbered train tracking window in the freeze record. The frames are consecutive, so an identity switch can be distinguished from a missing box.

`rv-seq-01` and `rv-seq-02` are absent. The freeze file is not an input that this procedure rewrites.

## Workload

Two people are required. Person A annotates. Person B adjudicates and has not drawn these boxes.

| Work | Frames | What "done" means |
|---|---:|---|
| Detection objects | 24 | Every eligible road user is boxed, or an ignore region explains an excluded blob. Shorter side under 16 px is not boxed. |
| Attributes | 24 | Occlusion, truncation, difficulty, and lane are set on every object. Lane is `UNDETERMINABLE` when the footprint is ambiguous. |
| Missed-object review | 24 | Person A records, for each frame, that the frame was scanned for objects that are not yet boxed. |
| Tracking identities | 15 | One persistent id per object across frames 400–414, including the frame where a track starts or ends, occlusion, and outside. |
| Adjudication | 39 | Person B checks the raw frame with any model proposal hidden, then either accepts the row as `adjudicated` with an adjudication id or sends it back. |
| Scorable-frame approval | 39 | A separate approval row names the video, the source frame, `exhaustive=true`, `approved=true`, and Person B's id. |

No current CVAT box is already verified. Model-assisted labels stay `model_assisted_pending` until Person B changes that origin. Do not write an adjudication id onto a box Person B has not reviewed.

## Scoring gate

`evaluation/tools/score_evaluation.py` scores a frame only when all three are true:

- The approval row says the frame is exhaustive and names an adjudicator.
- Every object on that frame has origin `manual` or `adjudicated`.
- The recording is not in the test split.

An approved frame that still contains a model-assisted or interpolated box is refused, rather than scored with that box dropped. Predictions on an unapproved frame are ignored. Counts and tracking use confidence 0.25. Average precision keeps every score on an approved frame.

The held-out test section of the report stays `not run`.
