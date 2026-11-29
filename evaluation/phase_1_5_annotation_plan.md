# Phase 1.5 annotation plan

The independent dataset is frozen as `independent-0.1.0-freeze-1` in [the freeze record](freeze/independent_dataset_freeze.json). Schema version `0.1.0`. Sampling seed `20261122`. RoadVision has not been run on these six recordings. Do not start it on a test recording during this phase.

The label rules are [the annotation protocol](annotation_protocol.md). The CVAT controls are [the CVAT workflow](cvat_workflow.md). Paste `evaluation/cvat_labels.json` into the project. The known limits of these six drives are [the limitations note](dataset_limitations.md).

## Workload

| Work | Count | Where |
|---|---:|---|
| Exhaustive detection frames | 360 | 60 frames in each of the six recordings |
| Tracking segments | 4 | 90 frames each: `rv-seq-02`, `rv-seq-03`, `rv-seq-05`, `rv-seq-06` |
| Tracking frames | 360 | Contiguous source-frame windows in the freeze record |
| Detection-only recordings | 2 | `rv-seq-01` and `rv-seq-04` |

`evaluation/annotation_tasks.csv` is the task list. `evaluation/annotation_task_frames.csv` is the upload map. For a detection task, `source_start_frame` and `source_end_frame` are the first and last sampled frames, not a contiguous range. The frame table lists every source index. For a tracking task those two columns are the contiguous window.

CVAT frame 0 is the first uploaded file. A detection image's source frame comes from its filename and from the frame table. A tracking frame's source frame is `tracking_start_frame + cvat_frame`.

## Task order

Annotate train, then validation, then the held-out test split.

| Order | Task | Split | Upload |
|---:|---|---|---|
| 1 | `det-rv-seq-05` | train | 60 PNGs, image task |
| 2 | `det-rv-seq-06` | train | 60 PNGs, image task |
| 3 | `trk-rv-seq-05` | train | lossless MP4, interpolation task |
| 4 | `trk-rv-seq-06` | train | lossless MP4, interpolation task |
| 5 | `det-rv-seq-03` | validation | 60 PNGs, image task |
| 6 | `det-rv-seq-04` | validation | 60 PNGs, image task |
| 7 | `trk-rv-seq-03` | validation | lossless MP4, interpolation task |
| 8 | `det-rv-seq-01` | test | 60 PNGs, image task, blind |
| 9 | `det-rv-seq-02` | test | 60 PNGs, image task, blind |
| 10 | `trk-rv-seq-02` | test | lossless MP4, interpolation task, blind |

The first task is `det-rv-seq-05`: daytime highway, train split, 60 exhaustive frames, source indexes already in the filenames.

## How to create a task

Use a private CVAT project. One task per row. Leave the filenames unchanged and upload detection frames in the sorted filename order already written in the frame table.

Upload a tracking task as the lossless MP4 named in `upload_path`. Do not upload `tracking/frames/` as the task: CVAT treats a PNG upload as annotation mode and will not keep one interpolated track. Do not upload the `mp4v` preview clip written during extraction. Those pixels are not the source PNGs.

Each lossless file was decoded and compared with its PNGs. The maximum absolute pixel difference was 0. `package.json` beside the file stores that result and the file checksum. After upload, CVAT may recompress the browser preview. Draw the track there, then check every scored box against the PNG named in the frame table.

Leave the video start, stop, and frame step unset. Set the tracking segment size to 90 and the overlap to 0. Stop if the task mode is not `interpolation` or the frame count is not 90. Stop a detection task if its count is not 60.

## What to label

On every detection frame, box every identifiable object in the six classes whose visible shorter side is at least 16 pixels. Draw the visible extent only. Set `occlusion`, `truncation`, `difficulty`, and `lane_membership` on every object. `lane_membership` is `IN_LANE`, `OUT_LANE`, or `UNDETERMINABLE`. It is the ego lane, not the whole road. `rv-seq-04` will often be `UNDETERMINABLE` because the road is unmarked.

Draw an `ignore` rectangle over an unlabeled blob that would make a later false-positive review ambiguous, including objects below 16 pixels and objects outside the six classes. An ignore region is neither a positive nor a negative. The `ignore` label has no attributes.

On a tracking window, keep one track id for one physical vehicle. Mark the shape outside when it leaves the frame. If two vehicles could be the continuation, end the old id and start new ids. `approach_label` is optional and belongs only on tracking. Leave it blank until someone has watched the track. Blank means not judged. `UNCERTAIN` means the image was judged and the apparent scale was not clear.

A hand-drawn keyframe with no model source is `label_origin=manual`. An interpolated draft stays `interpolated_pending` until a reviewer checks the raw PNG with the draft hidden. A box that still shows its draft origin is not ground truth. Do not create placeholder boxes in this repository.

## Provenance and review

Every scored row needs an `annotator_id`. A second person reviews every `difficult`, `UNDETERMINABLE`, and `UNCERTAIN` row, plus a random 10% of the other rows. A disagreement is rewritten once as `adjudicated` with an `adjudication_id`. The earlier row stays in the version history.

Export detection as CVAT for images 1.1 and tracking as CVAT for video 1.1. Keep the XML outside Git. Import with `evaluation/tools/import_cvat.py`, pointing `--extraction` at that sequence's `extraction_manifest.csv` and `--dataset` at `evaluation/independent_manifest.csv`. The importer quarantines a missing lane, an ambiguous occlusion, a box outside the frame, a filename that is not in the extraction manifest, and a pending origin marked as already verified.

Test rows whose `label_origin` is still pending fail validation. Metrics skip every pending row on every split.

## Held-out test split

`det-rv-seq-01`, `det-rv-seq-02`, and `trk-rv-seq-02` are blind. Automatic detectors stay off on every task, and they stay off on the test tasks in particular. Do not import a RoadVision prediction, a CVAT automatic detection, or any other model file into a test task.

Do not run RoadVision on `rv-seq-01` or `rv-seq-02` while those frames are being annotated. Do not look at train or validation predictions as a guide for a test box. The test groups stay in `test`. They are not used to change a threshold, pick a model, or design a rule.

Finish the human export for a test task before any RoadVision output on that recording is opened. A model-assisted box on a test frame needs a second person and an `adjudication_id` after a raw-frame check with the proposal hidden. This phase does not use model proposals at all.
