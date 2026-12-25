# Independent perception evaluation

This directory defines the independent RoadVision benchmark. It does not replace the Phase 7 audit, and it does not contain videos.

The six-sequence dataset is frozen in [the freeze record](freeze/independent_dataset_freeze.json). Evaluation engineering for the 39-frame development subset is recorded in [the Phase 1.5 status](phase_1_5_status.md). That work did not produce a verified accuracy number. The collection rules below are the design that was executed, not an open request to gather a new dataset.

Phase 7 measured one local drive, `data/videos/test_drive.mp4`, with 1,728 frames. `scripts/create_evaluation_dataset.py` drew 60 timeline-stratified frames with seed 42 and then added 20 challenge frames from the system's own events, crowded frames, and `UNKNOWN` lane labels. Twenty-four frames are marked reviewed. The annotation file has 58 boxes on 25 frames, all of them `car` or `truck`, and frame 581 is annotated without a reviewed flag. Some boxes were edited after the predictions were on screen. Lane labels in that file use `UNKNOWN`, which is also the software's refusal label. Object ids restart every frame, so they are not tracks.

From that audit, class-aware matching at IoU 0.50 produced a detection F1 of 0.8387 on 20 random frames. That number is precision, recall, and F1 at one threshold. It is not mAP. Lane association on the matched random boxes was 18.9% strict accuracy, 27.0% definite coverage, and 70.0% selective accuracy, with most matched boxes left `UNKNOWN` by the software. Tracking continuity came from the system's own ids. No identity ground truth exists, so IDF1 and HOTA were not measured. All eight evidence episodes were visually uncertain, and the review looked only at episodes the system had already emitted.

Those figures stay historical. The scripts that produced them can still compute an IoU and a greedy class-aware match. They read the old `UNKNOWN` lane field and the old single-video paths, so they are not the scorer for this benchmark.

## Dataset to collect

Collect 6 sequences from independent drives, inside the proposed range of 5 to 8. Aim for about 60 detection frames each, 360 frames in total, inside the proposed range of 300 to 500. Add 4 tracking segments of 90 frames, about 3 seconds at 30 fps, inside the proposed range of 3 to 5 segments. The example manifest is this plan with `source=planned`. It is not a claim that the files exist.

Cover more than one condition across the six drives: highway daylight, urban daylight, a junction, dusk or rain, and dense following traffic. The local reference drive is not one of the six. If it is listed at all, its split is `historical`.

## Split

Assign whole `recording_group` values, never individual frames. Two files share a group when they come from the same continuous capture or from the same camera with less than 60 seconds between them. A group has one split. The validator rejects a group that appears in two.

The initial quota is 2 test, 2 validation, and 2 train sequences. Freeze the test groups, their frame counts, and their sampled indexes before running RoadVision on them. Do not move a group after that freeze. Test footage is not used to change a threshold or choose a model.

Detection frames, once a video is frozen, come from `stratified_frame_indices` in `evaluation/tools/validate_evaluation.py`. The reserved seed is `20261122`, using Python's `random.Random`, 6 timeline bins, and 10 frames per bin. Exclude the tracking window. The function does not use NumPy, because a NumPy seed would not reproduce these indexes.

## Where footage may come from

The primary source is video recorded for this project. Keep faces, plates, and private property in mind, and keep the files out of Git.

These public sets are candidates only. Confirm the current license, the redistribution rules, and the actual label fields on the files you would download before using any of them.

| Candidate | Why it is relevant | What to verify |
|---|---|---|
| BDD100K | Driving video, boxes, and lane markings | Current Berkeley terms. Whether the files include identity tracks and any ego-lane attribute. They do not already use this protocol. |
| KITTI Tracking | Boxes and track ids on driving video | The commonly cited terms are CC BY-NC-SA. Downloading requires registration. There is no ego-lane membership label. |
| nuScenes | Camera images with tracked objects | Non-commercial and commercial terms differ. A 3D box is not one of these 2D lane labels. |
| Waymo Open Dataset | Large driving set with 2D boxes and tracks | The research license and any restriction on derived benchmarks. Ego-lane membership is not the published label. |
| CULane, TuSimple, CurveLanes | Lane markings | Useful for lane geometry, not for vehicle detection or tracking. |
| MOTChallenge | Public tracking scores | Mostly pedestrians, and the usual terms restrict commercial use. A weak fit for an ego-lane driving benchmark. |

## Metrics

Score only rows whose `label_origin` is `manual` or `adjudicated`. If that box began as an interpolation or a model proposal, the pending row stays in the version history, and a reviewer has verified the box on the raw frame with the proposal hidden. A rewritten origin with no remaining provenance is not ground truth.

Precision, recall, average precision, and mean average precision use class-aware one-to-one matching at IoU 0.50. They require every evaluated frame to box every eligible object, and they require the ignore region for every excluded object that would otherwise create a false positive. Eligible objects are the six road-user classes that are identifiable and at least 16 pixels on the shorter side. Ignore regions count as neither positives nor false positives. Report per-class counts at the current confidence of 0.25, and keep the detector scores when computing AP50 or mAP50:95. A frame that marks only the obvious vehicles does not support those metrics.

Tracking metrics are HOTA, IDF1, identity switches, and fragmentations. Compute them only on a tracking window in which every frame is human-verified. Keyframe-only labels make those numbers look like identity errors when they are really missing boxes.

Lane association, on matched boxes whose ground truth is `IN_LANE` or `OUT_LANE`:

- Strict accuracy counts a predicted `UNKNOWN` as wrong.
- Definite coverage is the fraction of those boxes where the prediction is `IN_LANE` or `OUT_LANE`.
- Selective accuracy is the accuracy inside that definite subset.
- The confusion matrix has ground-truth rows `IN_LANE`, `OUT_LANE`, and `UNDETERMINABLE`, and prediction columns `IN_LANE`, `OUT_LANE`, and `UNKNOWN`. The `UNDETERMINABLE` row is reported and is not an error.

The current associator has no confidence score, so there is no accuracy-versus-coverage curve to draw. Publish the single operating point. A curve waits until a real score exists.

Apparent approach is agreement between the human label and the system's image-space state on frames where the human label is present and is not `UNCERTAIN`. Report the `UNCERTAIN` rate beside the agreement. Where a whole segment was reviewed, temporal overlap can match human apparent-approach intervals to system episodes. Reviewing only the system's episodes does not measure recall. None of these figures is a collision-warning accuracy or a calibrated time to contact.

## Prepare frames for annotation

The preparation command reads a manifest and a source video. It checks the id, the recording group, the split, the resolution, the frame count, and the frame rate. It hashes the file, samples 60 detection frames, and copies the manifest's tracking window. It does not run RoadVision, and it does not draw boxes.

```bash
python evaluation/tools/prepare_dataset.py \
    --manifest path/to/manifest.csv \
    --video rv-seq-01=data/evaluation/raw/rv-seq-01.mp4 \
    --output data/evaluation/prepared
```

A sources table with columns `video_id,path` can replace repeated `--video` arguments. `--only rv-seq-01` prepares one row. An existing output directory is left untouched unless `--overwrite` is set. A sequence that cannot supply six bins of ten frames, after the tracking window is removed, stops with an error. The policy is not shortened to fit.

The local reference drive is a workflow pilot only. Its split in `evaluation/pilot_manifest.csv` is `historical`, and the window 200–289 is a fixed 90-frame offset, not a window chosen from model output.

```bash
python evaluation/tools/prepare_dataset.py \
    --manifest evaluation/pilot_manifest.csv \
    --video rv-historical-01=data/videos/test_drive.mp4 \
    --output data/evaluation/pilot
```

Each sequence directory contains `detection_frames/`, `tracking/frames/`, a tracking MP4, `extraction_manifest.csv`, and `source_metadata.json`. Image names embed the 1-based source frame, zero-padded so a sorted upload keeps source order. The same command on the same file produces the same source indexes. `source_metadata.json` records the seed, the bin count, the excluded frames, and the SHA-256 of the source.

### CVAT

The task setup, the export choice, and the import command are in [the CVAT workflow](cvat_workflow.md). The 20-frame tracking pilot is in [the tracking pilot](tracking_pilot.md). In short, create two tasks per sequence.

- Detection: import `detection_frames/` as images. The filenames sort in source-frame order. CVAT numbers those images from 0. `extraction_manifest.csv` maps that CVAT index to `source_frame`, which is the RoadVision frame.
- Tracking: current CVAT makes a PNG upload an annotation task and a video upload an interpolation task. Persistent tracks need interpolation mode. The 20-frame pilot video is described in [the tracking pilot](tracking_pilot.md). The PNGs remain the frames to judge. The 90-frame extraction clip is a separate re-encoded file. The importer reads `cvat_frame` from the extraction manifest. For a task that starts at the manifest's tracking start, CVAT frame 0 is `tracking_start_frame` and CVAT frame `k` is source frame `tracking_start_frame + k`.

Leave automatic detectors off for any task whose split is `test`. Export CVAT for video 1.1. Add 1 to a detection image's CVAT index only through the manifest map, because those images are not consecutive source frames. For the tracking clip, add `tracking_start_frame` to the CVAT index. Keep the pending provenance rows described in the annotation protocol.

Raw videos, extracted frames, and exports stay in the ignored `data/evaluation/raw/`, `prepared/`, and `pilot/` directories. Recordings can show faces, plates, and private property. Keep them on access-controlled storage, do not commit them, and do not treat possession of a file as permission to redistribute it. Delete the copies when the annotation project no longer needs them. Choose and freeze test sequences before opening any model output on them.

## Layout

```text
evaluation/
    README.md
    annotation_protocol.md
    dataset_manifest.example.csv
    annotations.example.csv
    pilot_manifest.csv
    schemas/labels.json
    cvat_workflow.md
    tracking_pilot.md
    fixtures/
    tools/validate_evaluation.py
    tools/prepare_dataset.py
    tools/freeze_dataset.py
    tools/import_cvat.py
    tools/prepare_tracking_pilot.py
    tools/report_tracking_qc.py
```

Videos, extracted frames, and CVAT exports stay outside Git. `.gitignore` ignores `evaluation/local/` and the video, frame, image, and export folders under `data/evaluation/`. The small Phase 7 CSVs that are already tracked stay where they are. Their images were already ignored.

Check the example tables with:

```bash
python evaluation/tools/validate_evaluation.py \
    evaluation/dataset_manifest.example.csv \
    evaluation/annotations.example.csv
```

## Decisions still open

The six recordings, their splits, and their sampled indexes are frozen in [the freeze record](freeze/independent_dataset_freeze.json). The limits of that choice are in [the limitations note](dataset_limitations.md). Phase 1.5 annotation starts from [the annotation plan](phase_1_5_annotation_plan.md). RoadVision has not been run on the test recordings.

- The anonymized annotator ids and who performs adjudication.
- Whether the 90-frame tracking windows should grow after a timed pilot.
- A proxy mAP and HOTA now exist for the 39-frame subset. They use Person A's model-assisted labels and are not a verified benchmark. The first verified number still waits for a second person.
