# Development subset operations

The 39-frame subset is an interim engineering benchmark. It is not the held-out test. Tasks 1–10 are the frozen full tasks and are not the workspace for this subset.

## Workspace

| Person | Role | Job | Frames | Drafts |
|---|---|---|---:|---:|
| A | detection | http://localhost:8080/tasks/11/jobs/11 | 24 | 76 model-assisted rectangles |
| B | detection | http://localhost:8080/tasks/12/jobs/12 | 24 | none |
| A | tracking | http://localhost:8080/tasks/13/jobs/13 | 15 | 79 boxes in 6 groups |
| B | tracking | http://localhost:8080/tasks/14/jobs/14 | 15 | none |

Frame order is `evaluation/development_subset_frame_map.csv`. `subset_frame` is the index inside these jobs. `source_frame` is the original recording index.

Nine detection frames have no draft, because the existing 0.35 proposals did not contain a box there. Person A draws those from the image. The frames are subset indexes 0, 4, 5, and 6 through 11.

Tracking boxes are direct detections. A missing frame is the absence of a box, not an interpolated rectangle. The CVAT group number is the draft identity. A one-frame group is not evidence that the identity is wrong; it is also not a verified identity. No group in this window is a single frame.

## Person A

1. Open job 11, then job 13. Do not open jobs 12 or 14.
2. On each frame, correct boxes that do not cover the visible object, delete a box that is not an eligible road user, and draw every missed object whose visible shorter side is at least 16 pixels. Classes are person, bicycle, car, motorcycle, bus, and truck. Do not box the ego vehicle or the dashboard.
3. Set lane, occlusion, truncation, and difficulty on every box. Use `UNDETERMINABLE` when the road-contact footprint does not show the ego lane. Do not decide the lane from the box's horizontal position. Fog, distance, and blur are difficulty, not occlusion. Use truncation `edge` only when the image border cuts the object. If occlusion is `partial` or `heavy`, turn the occlusion checkbox on. If it is `none`, leave the checkbox off.
4. On the tracking job, keep one group number for the same physical object across frames 400–414. Start a new group when the object is different. Do not invent a box on a frame where the object is gone.
5. When the frame has been scanned for every eligible object, apply the `exhaustive_scan` tag to that frame. Opening the frame does not do this.
6. Press `D` for the previous frame and `F` for the next frame. Press `?` in the job for the rest of the shortcuts.
7. Check progress with:

```bash
python evaluation/tools/subset_checklist.py
```

A frame stays open while any required attribute is unset, a box is invalid, the occlusion checkbox disagrees, or the exhaustive tag is missing. The checklist does not mark the CVAT job completed.

## Person B

Jobs 12 and 14 currently hold an automated YOLOv8m second pass, `source=auto`, `label_origin=automated_second_pass`. That pass has no reviewer id and no `exhaustive_scan` tags. It is not Person B.

Before a person annotates, restore the empty jobs from `data/evaluation/prepared/development_subset/backups/task12_before_automated_second_pass_20261130T131131Z.json` and `task14_before_automated_second_pass_20261130T131131Z.json`. Do not treat those boxes as a human first pass or as independent verification. The automated comparison is `evaluation/development_subset_automated_comparison.json`.

Person B is a different person from the Person A reviewer. During the human pass, open only the restored empty jobs. Do not open jobs 11 or 13, the disagreement page, or any draft file.

| Job | Open this |
|---|---|
| 24 detection frames | http://localhost:8080/tasks/12/jobs/12 |
| 15 tracking frames | http://localhost:8080/tasks/14/jobs/14 |

Both jobs are image tasks, so CVAT does not interpolate a track. Select an object and press `Ctrl+B` to copy it onto the following frames, then correct the copies. `Ctrl+C` and `Ctrl+V` copy one box onto the frame you are viewing. `N` repeats the last drawing setup. `F` moves forward and `D` moves back. `Ctrl+S` or `Command+S` saves. `F1` lists every shortcut.

On each frame, draw every eligible road user whose visible shorter side is at least 16 pixels. Classes are person, bicycle, car, motorcycle, bus, and truck. Do not box the ego vehicle or the dashboard. Set lane, occlusion, truncation, and difficulty on every box. Use `UNDETERMINABLE` when the road-contact footprint does not show the ego lane. Do not decide the lane from the box's horizontal position. Fog, distance, and blur are difficulty, not occlusion. Use truncation `edge` only when the image border cuts the object. If occlusion is `partial` or `heavy`, turn the occlusion checkbox on. If it is `none`, leave it off.

The detection frames, in job order, are `rv-seq-03` source 90, 832, 1272, 1919, 2527, 3063; `rv-seq-04` source 125, 2554, 4499, 7427, 9093, 11419; `rv-seq-05` source 40, 225, 506, 616, 801, 1001; `rv-seq-06` source 50, 760, 1557, 2350, 3019, 3653. The tracking frames are `rv-seq-05` source 400 through 414. Press `G`, click each box that is the same physical object, and give that object one group number on every frame where it is visible. Do not draw it on a frame where it is gone.

Switch to the tag workspace, select `exhaustive_scan`, and press `N` only after the whole frame has been scanned. Opening the frame does not add the tag.

Check progress with:

```bash
python evaluation/tools/subset_checklist.py --person b
```

The checklist reads jobs 12 and 14. When every frame is complete it exports both passes and writes `evaluation/development_subset_disagreements.json`. Until then it does not open Person A's annotations. Matching boxes stay unadjudicated. Then run:

```bash
.venv/bin/python evaluation/tools/person_b_resolution_server.py
```

Open http://127.0.0.1:8768. Enter a reviewer id other than Person A's. Accept A, accept B, or redraw each listed disagreement while looking at the original frame. Use the agreement button once for the objects that already match. Save the approval tables only after both of those are done. That save does not score the subset and does not change jobs 11 or 13.

## Resume after approval

Put the approvals in `evaluation/development_subset_approvals.csv` with columns `video_id,frame_index,exhaustive,approved,adjudicator_id`. `frame_index` is the source frame. Put the accepted objects in `evaluation/development_subset_adjudicated.csv` with `label_origin` of `adjudicated` and an `adjudication_id`.

Then run:

```bash
python evaluation/tools/score_development_subset.py
```

Until those files exist, the command stops and does not run RoadVision. The configuration recorded in `evaluation/development_eval_config.json` was written before any development metric. The held-out test is unused.
