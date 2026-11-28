# CVAT annotation pilot

This is the manual procedure for turning prepared frames into evaluation rows. It does not start CVAT, and it does not upload a recording anywhere. Run CVAT on a machine you control, or use a private project. The historical drive in `evaluation/pilot_manifest.csv` is a workflow pilot. Its split is `historical`. Labels imported from it are not the independent test set.

The detection pilot for `rv-historical-01` has a real CVAT image export. The tracking pilot does not yet have a human-annotated export. Synthetic files in `evaluation/fixtures/` cover the converter. Imported historical labels are not the independent test set.

## 1. Detection task

Prepare the sequence first. Upload only `detection_frames/` as an image task, in filename order. The names already contain the 1-based source frame. Leave the filenames unchanged. CVAT will number the images from 0. `extraction_manifest.csv` is the map from that number, and from the filename, back to `source_frame`.

Do not import RoadVision predictions into a task whose split is `test`.

## 2. Tracking task

The 20-frame historical procedure is in [the tracking pilot](tracking_pilot.md). Current CVAT sets the task mode from the file type: PNG and JPEG uploads become annotation tasks, and a video upload becomes an interpolation task. Annotation mode does not keep a persistent interpolated track, so uploading the PNGs does not by itself produce a CVAT for video 1.1 track export.

The PNGs in `tracking/frames/` are the decoded source frames. The MP4 beside them is a re-encoded convenience clip. Use the PNGs when deciding a box.

The importer reads `cvat_frame` from `extraction_manifest.csv`. It does not add a fixed historical offset. For a task whose first uploaded frame is the manifest's tracking start, CVAT frame 0 is `tracking_start_frame`, and CVAT frame `k` is source frame `tracking_start_frame + k`. For the historical pilot that start is source frame 200. The full window runs through source frame 289. The 20-frame pilot uses source frames 200–219, which are already CVAT frames 0–19 in that manifest.

## 3. Labels and attributes

Create one rectangle label for each class, plus `ignore`:

`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`, `ignore`

On the six object labels, add these attributes. Do not give them defaults. An empty value is a missing judgment, and the importer will quarantine it rather than guess.

| Attribute | Values |
|---|---|
| lane_membership | `IN_LANE`, `OUT_LANE`, `UNDETERMINABLE` |
| occlusion | `none`, `partial`, `heavy` |
| truncation | `none`, `edge` |
| difficulty | `normal`, `difficult` |
| approach_label | empty, or `APPARENT_APPROACH`, `APPARENT_RECESSION`, `APPARENT_STABLE`, `UNCERTAIN` |
| label_origin | empty, `manual`, `interpolated_pending`, `model_assisted_pending`, `adjudicated` |
| adjudication_id | text, only when the origin is `adjudicated` |

`lane_membership` is the ego lane, not the whole road. `UNDETERMINABLE` means the annotator cannot tell. It is not RoadVision's predicted `UNKNOWN`.

`approach_label` belongs on the tracking task. Leave it blank until someone has watched the track. Blank means "not judged." `UNCERTAIN` means someone judged the image and could not tell. Neither is a physical time to contact.

The `ignore` label needs no attributes. Draw it over a region that should not count as a positive or as a false positive.

## 4. Boxes and identities

Draw the visible extent in the original pixel frame. A box that crosses the image border is rejected.

On a tracking task, keep one CVAT track id for one physical vehicle. The importer copies that id unchanged. It does not mint a new id when one is missing. If the vehicle leaves the frame, mark the shape outside. An outside shape is recorded as a warning and does not become a box. If it returns and the continuation is unambiguous, continue the same track. If two vehicles could be the continuation, start a new track.

Use `occlusion=heavy` when more than half of the outline is hidden, and `partial` otherwise. The CVAT occluded checkbox alone does not say which. If the checkbox is on and the attribute is empty, the box is quarantined.

Interpolation may draft the frames between keyframes. Those shapes stay `interpolated_pending`. A box proposed by a model stays `model_assisted_pending`, including when CVAT marks the source as `auto`, `semi-auto`, or `file`. Neither origin is ground truth. Verify the box on the raw frame with the proposal hidden, keep the pending row in the export history, and only then set `label_origin` to `manual` or, with a second person and an `adjudication_id`, to `adjudicated`. A keyframe drawn by hand, with no model source, is `manual`.

## 5. Export

Export the detection task as CVAT for images 1.1. That file contains `<image>` elements and boxes. Export the tracking task as CVAT for video 1.1. That file contains `<track>` elements and per-frame boxes, including interpolated and outside states.

Do not put both structures in one file. The importer rejects a mixed document. Keep the export on private storage.

## 6. Import

```bash
python evaluation/tools/import_cvat.py \
    --task detection \
    --export path/to/detection.xml \
    --extraction data/evaluation/prepared/rv-seq-01/extraction_manifest.csv \
    --dataset path/to/manifest.csv \
    --annotator-id ann-a \
    --output data/evaluation/prepared/rv-seq-01/annotations.csv \
    --warnings data/evaluation/prepared/rv-seq-01/import_warnings.csv
```

Use `--task tracking` for the track export. `--annotator-id` is the person responsible for the export. The tool does not invent that id.

For the historical pilot, point `--dataset` at `evaluation/pilot_manifest.csv` and `--extraction` at `data/evaluation/pilot/rv-historical-01/extraction_manifest.csv`. The command prints that the split is a workflow pilot.

## 7. Validate

The importer runs the evaluation schema check before it leaves `annotations.csv` in place. You can repeat it:

```bash
python evaluation/tools/validate_evaluation.py \
    path/to/manifest.csv \
    path/to/annotations.csv
```

Every shape in the export is either a row in `annotations.csv` or a row in `import_warnings.csv`.

## 8. Ambiguous cases

| Warning | What to do |
|---|---|
| `missing_lane` or `invalid_lane` | Choose `IN_LANE`, `OUT_LANE`, or `UNDETERMINABLE`. Do not leave the attribute blank. |
| `ambiguous_occlusion` | Set `occlusion` to `none`, `partial`, or `heavy`. Match the occluded checkbox. |
| `missing_attribute` | Set `truncation` and `difficulty`. |
| `unknown_class` | Remove the shape, or redraw it as one of the six classes or `ignore`. |
| `box_outside` | Redraw the box inside the frame. |
| `outside` | Expected when a track has left the frame. It is not a box. |
| `mapping_error` | The image name or CVAT frame is not in the extraction manifest. Re-upload the prepared files without renaming them. |
| `mapping_conflict` | The CVAT image id does not match the manifest's `cvat_frame` for that filename. Upload `detection_frames/` in sorted filename order. |
| `provenance_conflict` | A pending or assisted box was also marked `manual` or `adjudicated`. Keep the pending origin until the raw-frame check is real. |
| `pending_on_test` | A test sequence cannot store an unverified box in the scored table. Verify it, or leave it in the warnings file. |
| `missing_track_id` | The tracking task lost its CVAT track id. Restore the track. Do not type a guessed id into the CSV. |

The synthetic fixtures cover a mapped detection box, an ignore region, an unknown class, a missing lane, a box past the frame, a filename that is not in the manifest, an image id that disagrees with the manifest, a track that keeps id `7` across a keyframe and an interpolated frame, an outside state, an occluded box with no severity, an unknown class, a model-proposed box, and a CVAT frame that is not in the clip.
