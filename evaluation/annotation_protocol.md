# Annotation protocol

This protocol is for the independent benchmark. It does not change the labels already stored in `data/evaluation/roadvision_v1/`. Those Phase 7 labels stay an exploratory audit.

RoadVision's own outputs use `UNKNOWN` when the software refuses a lane or motion label. Annotators do not use that word. An annotator who cannot decide writes `UNDETERMINABLE` for lane membership or `UNCERTAIN` for apparent approach.

## Coordinates and identity

Each sequence has a stable `video_id` such as `rv-seq-02`. The id is fixed before anyone looks at a prediction.

`frame_index` is 1-based. Frame 1 is the first frame a normal decoder returns. RoadVision uses the same index: `time_seconds = (frame_index - 1) / fps`.

Boxes are axis-aligned `x1, y1, x2, y2` in the original frame. The origin is the top-left pixel, `x` increases to the right, and `y` increases downward. Units are pixels of the full-resolution frame, not of a resized preview. A valid box satisfies `0 <= x1 < x2 <= width` and `0 <= y1 < y2 <= height`.

`dataset_version` on every row matches `evaluation/schemas/labels.json`. `annotator_id` is a stable name or an anonymized id such as `ann-a`.

## Vehicle detection

Label these classes, which are the COCO classes RoadVision already requests from YOLO11n:

| Class | COCO id |
|---|---:|
| person | 0 |
| bicycle | 1 |
| car | 2 |
| motorcycle | 3 |
| bus | 5 |
| truck | 7 |

Do not invent boxes for traffic lights, signs, animals, or the ego vehicle. If an unlabeled blob would make a later false-positive review ambiguous, draw an `ignore_region` around it. Ignore regions are neither positives nor negatives.

Draw the visible extent only. Do not complete a hidden silhouette.

- `occlusion=none`: the visible outline is essentially complete.
- `occlusion=partial`: something hides part of the object, and at least half of the expected outline remains visible.
- `occlusion=heavy`: more than half of the expected outline is hidden. Keep the box when the class is still identifiable.
- `truncation=edge`: the image border cuts the object. The box stops on the border.
- `truncation=none`: the border does not cut it.

Skip an object when its class is not identifiable, or when the visible box has a shorter side under 16 pixels and the class would be a guess. Mark `difficulty=difficult` when the class is identifiable but blur, glare, night, or an unusual pose makes the box or the class easy to dispute. `difficulty=normal` is the ordinary case.

Precision, recall, average precision, and mean average precision require an exhaustive frame. Every eligible object is boxed. An eligible object belongs to one of the six classes, is identifiable, and has a visible shorter side of at least 16 pixels. An object that fails that rule, and any object outside the six classes, is excluded. When a prediction on an excluded object would otherwise become a false positive, draw an `ignore_region`. That region is the explicit ignore policy: it is not a positive, and it is not a place where a false positive is counted. A frame that marks only the obvious vehicles does not support those four metrics.

## Multi-object tracking

Tracking labels exist only inside the manifest window `tracking_start_frame` through `tracking_end_frame`. Every object row in that window has a `track_id`. The id is unique to one physical vehicle inside that `video_id` and is never reused.

Keep the same id while the vehicle remains identifiable, including through a short full occlusion when only one continuation is plausible. If two vehicles could be the continuation, end the old id and start new ids. Do not choose the prettier path.

End a track when the vehicle leaves the frame, the segment ends, or the vehicle stops being identifiable. A later return is a new id unless the continuation is unambiguous.

`difficulty=difficult` also covers an identity the annotator does not fully trust. A second person reviews those rows. If the review still cannot tell the vehicles apart, the ids stay split.

CVAT interpolation and any detector or tracker proposal are drafts. Keep that provenance. An interpolated draft is stored as `label_origin=interpolated_pending`. A box born from a model is stored as `model_assisted_pending`. Those rows stay in the version history after review. They are not ground truth.

A draft becomes evaluation ground truth only after an independent check on the raw frame, with the proposal hidden. The reviewer records `annotator_id`. A model-assisted draft needs a second person, and the scored row is `adjudicated` with an `adjudication_id`. An interpolated draft needs the same raw-frame check. Confirming the picture while the interpolated box is still on screen does not clear it. Rewriting a pending origin to `manual` or `adjudicated` without that check, or deleting the pending row, drops the provenance and the box stays out of the scored set.

## Ego-lane membership

The ego lane is the lane the camera vehicle is driving in. It is not the whole drivable road, and it is not every lane that travels in the same direction.

Judge the vehicle's road-contact footprint, which is the part of the vehicle that meets the road, not the roof or the hood.

- `IN_LANE`: most of that footprint lies in the ego lane.
- `OUT_LANE`: most of it lies in another lane, on the shoulder, or on the opposing carriageway.
- `UNDETERMINABLE`: the annotator cannot tell.

Use `UNDETERMINABLE` when the lane boundaries are not visible enough, when a junction does not have a continuous ego lane, while the camera vehicle is crossing a boundary, or when a vehicle straddles a boundary so that neither side holds most of the footprint. If one side does hold most of it, label that side.

During the camera vehicle's lane change, the ego lane switches once the camera vehicle's center has crossed the marking. Until that crossing is clear, nearby vehicles whose side of the marking is unclear are `UNDETERMINABLE`.

`UNDETERMINABLE` is uncertainty in the label. It is not RoadVision's predicted `UNKNOWN`.

## Apparent-approach evidence

This label is optional and separate. It is used on tracking segments, not on isolated detection frames. A blank `approach_label` means the judgment has not been made. It does not mean `UNCERTAIN`.

Watch the track over time and judge the image. A vehicle that grows steadily in the image is `APPARENT_APPROACH`. One that shrinks steadily is `APPARENT_RECESSION`. One with no clear change is `APPARENT_STABLE`. Use `UNCERTAIN` when blur, occlusion, a turn, camera pitch, or a short visible life makes the image judgment unreliable.

The label may change across frames when the visual behavior changes. Do not smooth it to match a detector.

These words describe apparent scale in the image. They are not physical approach, not a closing speed, and not a time to contact. Do not copy them from RoadVision's growth estimate, approach state, or evidence episodes.

## Keeping the labels independent

1. Freeze the sequence list, the split, and the sampled frame indexes before opening any RoadVision prediction on that footage.
2. Annotate the raw frames. Do not import prediction overlays into the task.
3. Store `annotator_id` on every row.
4. A second person reviews every `difficult`, `UNDETERMINABLE`, and `UNCERTAIN` row, plus a random 10% of the other rows.
5. Disagreements are rewritten once, as `adjudicated`, with an `adjudication_id`. The earlier rows stay in the version history and are not the scored rows.
6. `dataset_version` changes when a label definition changes. A corrected box on an existing definition is a new annotation file version, not a silent edit.
7. Test sequences are not used to change thresholds, pick a model, or design a new rule. Train and validation may later support that work. The historical local drive is neither.

Interpolation and automatic proposals are allowed only as drafts. Test rows whose `label_origin` is still pending fail validation. Metrics skip every pending row, on every split, until the raw-frame check above has been recorded and the pending row is still available in the version history.

## CVAT workflow

No CVAT server is required to validate the tables in this repository.

Create one project. Use a rectangle label for each of the six classes, plus a rectangle label `ignore`. Add attributes:

- occlusion: `none`, `partial`, `heavy`
- truncation: `none`, `edge`
- difficulty: `normal`, `difficult`
- lane_membership: `IN_LANE`, `OUT_LANE`, `UNDETERMINABLE`
- approach_label: empty, or one of the four apparent-approach labels
- label_origin: `manual`, `interpolated_pending`, `model_assisted_pending`, `adjudicated`
- annotator_id
- adjudication_id

Detection samples are an image task. Export the chosen frames at the original resolution and name each file with the `video_id` and the 1-based frame index. Tracking segments are a video task, one segment per task, with track ids left on across occlusions that the protocol keeps.

Leave the test tasks free of CVAT's automatic detectors. Interpolation may draft a tracking task. Before a shape is scored, a reviewer verifies it on the raw frame with the draft hidden and leaves the pending row in the version history. A shape that still shows its draft origin stays `interpolated_pending` or `model_assisted_pending`.

Quality check inside CVAT: filter to `difficult`, `UNDETERMINABLE`, and `UNCERTAIN`, then review those jobs with a second account. Record the adjudication id in the attribute when the second account changes the label.

### Export

The canonical export is CVAT for video 1.1 XML. It keeps tracks, keyframes, outside flags, and attributes. Store it outside Git.

Derived tables for this repository:

- Detection and lane evaluation use the annotation CSV defined by `evaluation/tools/validate_evaluation.py`. One row per box. `track_id` is blank outside a tracking window.
- Tracking evaluation uses the same CSV with `track_id` filled. A MOT16 text file is a further derived view, not the stored source.

Conversion rules:

- CVAT frame ids are 0-based. `frame_index` is the extraction manifest's `source_frame` for that `cvat_frame`, not the CVAT index plus one. Adding one is right only when the uploaded sequence begins at source frame 1. A tracking clip that begins at `tracking_start_frame` maps CVAT frame `k` to source frame `tracking_start_frame + k`.
- Convert `xtl, ytl, xbr, ybr` to `x1, y1, x2, y2`. Do not clip a box into the frame. A box that extends outside the frame is an error.
- A shape with `outside=1` is a track state, not a positive box. A shape with `keyframe=0` that has not passed the raw-frame check is `interpolated_pending`.
- A shape created by an automatic tool is `model_assisted_pending` until a second person verifies it on the raw frame. The pending row stays in the version history.
- Map the MOT derived file as `frame, track_id, x, y, width, height, 1, class_id, visibility`. `frame` is already 1-based. `visibility` is `1`, `0.5`, or `0.2` for occlusion `none`, `partial`, and `heavy`. Ignore regions are omitted from the MOT file and retained in the CSV.
