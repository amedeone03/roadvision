# Tracking annotation pilot

This prepares a 20-frame tracking task for `rv-historical-01`, source frames 200–219. The split is `historical`. Labels from it check the workflow. They are not an independent accuracy measurement.

The prepared files are:

```text
data/evaluation/pilot/rv-historical-01/tracking_pilot/frames/
data/evaluation/pilot/rv-historical-01/tracking_pilot/frame_map.csv
data/evaluation/pilot/rv-historical-01/tracking_pilot/roadvision_tracking_pilot.mp4
```

`frame_map.csv` records CVAT frame 0–19, source frame 200–219, the video id, 1920×1080, the original PNG name, and the source-video SHA-256. The PNGs are byte copies of the extracted frames. The MP4 is a separate file for CVAT. It does not replace the PNGs.

## Why the PNGs are not uploaded as the CVAT task

Current CVAT chooses the task mode from the file type (`cvat/apps/engine/media_extractors.py`, `MEDIA_TYPES`). A PNG or JPEG upload becomes an annotation task. A video upload becomes an interpolation task. Annotation mode stores independent shapes. It does not keep one interpolated track across frames, and exporting it does not produce the `<track>` document the importer reads as a tracking task.

The detection pilot confirmed this on the CVAT instance already in use: that PNG task was exported with `<mode>annotation</mode>`.

There is no task-creation switch that turns a PNG sequence into interpolation mode. Sorting, image quality, and zip chunks do not change the mode. This environment has no CVAT credentials and no CVAT SDK, so the task was not created.

## Tracking video

`roadvision_tracking_pilot.mp4` is the file to upload. Regenerate it with:

```bash
python evaluation/tools/prepare_tracking_pilot.py \
  --encode data/evaluation/pilot/rv-historical-01/tracking_pilot
```

The command reads `frame_map.csv` and does not reorder, skip, or rewrite the PNGs.

| | |
|---|---|
| Encoder | FFmpeg 9.0 `libx264rgb` |
| Codec | H.264 High 4:4:4 Intra, `avc1`, pixel format `gbrp` |
| Settings | CRF 0, preset `medium`, keyframe interval 1, no audio |
| Frame rate | `30000/1001` (29.97002997 fps). The decoded rate is the same value. |
| Frames | 20 |
| Resolution | 1920×1080 |
| Order | CVAT 0–19, source frames 200–219 |
| Decoded difference | Maximum absolute difference 0 on every frame. Mean 0. Changed pixels 0. |

The check decoded the MP4 with OpenCV’s FFmpeg and compared each frame with the PNG named in `frame_map.csv`. The PNG bytes still match the extracted frames in `tracking/frames/`.

CVAT’s server reads video with PyAV and FFmpeg, then converts each frame to BGR. That is the path this file was built for. Two limits remain:

- The profile is H.264 4:4:4, not the usual 4:2:0 video profile. A decoder that only accepts 4:2:0 will reject the file. If CVAT does, stop and do not switch to the 90-frame clip.
- After upload, CVAT recompresses the frames it shows in the browser. The picture on screen can differ from the PNG. Draw the track there, then check every box against the original PNG.

## The 90-frame clip is a different file

`tracking/rv-historical-01_source_000200-000289.mp4` is not this pilot. Do not upload it.

- OpenCV wrote it with the `mp4v` codec while extracting the window. The clip has 90 frames at 1920×1080, so index 0 lines up with source frame 200 and index 19 with source frame 219. The pixels are not the PNGs: on those two frames the largest channel difference is 35 and 25, and the mean absolute difference is about 3.3 and 2.8. Nearly every pixel changes. A box drawn on the clip is not a box drawn on the original frame.
- The file contains source frames 200–289, 90 frames. CVAT frame 0 is still source 200, but frames 20–89 are source 220–289, which are outside this 20-frame pilot. A track that is not marked outside will be interpolated into those extra frames.

Use the PNGs in `tracking_pilot/frames/` as the pictures you judge. Do not upload the 90-frame clip for this pilot.

## Labels

Paste `evaluation/cvat_labels.json` into the CVAT Raw editor. It already has the seven labels the importer accepts: `person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, and `ignore`. Each road-user label has `lane_membership`, `occlusion`, `truncation`, and `difficulty`, with the schema values. `ignore` has no attributes.

`__undefined__` is only CVAT’s blank selector. It is not a completed annotation. Choose a real value before saving a box. `approach_label` is not on this label set, so the imported approach stays blank, which means not judged.

Leave automatic detectors off.

## Create the task by hand

1. In a private CVAT project, create a task named `RoadVision — Tracking Pilot`. Do not attach it to a project whose labels would replace these.
2. Paste `evaluation/cvat_labels.json` on the Raw tab and choose Done.
3. Upload only `data/evaluation/pilot/rv-historical-01/tracking_pilot/roadvision_tracking_pilot.mp4`. Do not add the PNGs. Do not upload `tracking/rv-historical-01_source_000200-000289.mp4`.
4. Leave the video start, stop, and frame step unset. Those controls would drop or renumber frames, and CVAT frame 0 would no longer be source frame 200. Sorting does not apply to a video.
5. Set segment size to 20 and overlap to 0 so the pilot stays one job.
6. Open the job only after the task metadata says mode `interpolation` and size 20. If the mode says `annotation`, or the size is not 20, stop. That task will not preserve this mapping.

No task URL exists yet. Do not treat a local folder as a created task.

## Annotate

Do this only in the interpolation task:

1. Open `RoadVision — Tracking Pilot`.
2. Choose Rectangle, then Track. Shape mode draws a box on one frame and does not keep an identity.
3. Draw the first box around each eligible road user: the six classes, identifiable, shorter side at least 16 pixels. Use `ignore` for an excluded object that would otherwise count as a false positive.
4. Keep one track id for one physical vehicle. CVAT assigns that id. Do not type a replacement.
5. Move the box when the vehicle moves. Each adjustment is a keyframe.
6. When the vehicle leaves the image, set Outside (`O`). An outside shape is not a box.
7. If the occlusion attribute is `partial` or `heavy`, turn on CVAT’s Occluded checkbox. If the checkbox is off, the attribute must be `none`. The two fields have to agree, or the box is quarantined.
8. Set `lane_membership`, `truncation`, and `difficulty` on every keyframe. `UNDETERMINABLE` means the lane cannot be judged. It is not the software label `UNKNOWN`.
9. Interpolation may fill frames between keyframes. Those frames stay `interpolated_pending` until you verify each one on the original PNG with the interpolated box hidden. Checking the box while it is still drawn does not verify it.
10. Save, then export **CVAT for video 1.1**. Unzip `annotations.xml` to `data/evaluation/pilot/rv-historical-01/tracking_pilot/export/annotations.xml`.

Detection-frame propagation is for independent images. It copies one box onto later images and is how the detection pilot repeated a car across frames that are not consecutive. Do not propagate on this tracking task. Use Track mode, and mark Outside when the object leaves.

## Import

After a real export exists:

```bash
python evaluation/tools/import_cvat.py \
  --task tracking \
  --export data/evaluation/pilot/rv-historical-01/tracking_pilot/export/annotations.xml \
  --extraction data/evaluation/pilot/rv-historical-01/extraction_manifest.csv \
  --dataset evaluation/pilot_manifest.csv \
  --annotator-id amedeone03 \
  --output data/evaluation/pilot/rv-historical-01/tracking_pilot/annotations.csv \
  --warnings data/evaluation/pilot/rv-historical-01/tracking_pilot/import_warnings.csv

python evaluation/tools/validate_evaluation.py \
  evaluation/pilot_manifest.csv \
  data/evaluation/pilot/rv-historical-01/tracking_pilot/annotations.csv

python evaluation/tools/report_tracking_qc.py \
  --export data/evaluation/pilot/rv-historical-01/tracking_pilot/export/annotations.xml \
  --annotations data/evaluation/pilot/rv-historical-01/tracking_pilot/annotations.csv \
  --warnings data/evaluation/pilot/rv-historical-01/tracking_pilot/import_warnings.csv \
  --mapping data/evaluation/pilot/rv-historical-01/tracking_pilot/frame_map.csv \
  --output data/evaluation/pilot/rv-historical-01/tracking_pilot/qc_report.md
```

The full extraction manifest is the right map. Its tracking rows already say CVAT frame 0 is source frame 200 and CVAT frame 19 is source frame 219. `frame_map.csv` is the same prefix. The importer follows `cvat_frame` from the file it is given. It does not add 200 itself, so a different sequence whose manifest starts at another source frame still maps.

Until `export/annotations.xml` exists, the quality-control command below only records that a person still has to annotate. It does not create boxes.

```bash
python evaluation/tools/report_tracking_qc.py \
  --export data/evaluation/pilot/rv-historical-01/tracking_pilot/export/annotations.xml \
  --output data/evaluation/pilot/rv-historical-01/tracking_pilot/qc_report.md
```
