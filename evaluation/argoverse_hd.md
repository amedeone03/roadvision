# Argoverse-HD evaluation

Argoverse-HD gives RoadVision detection and tracking labels that nobody on this project drew. It adds 2D boxes and track ids to the front camera of Argoverse 1.1. We use its validation set: 24 city drives, 15,062 frames at 30 fps, 1920×1200 pixels.

**No RoadVision score on it exists yet.**

## Terms

Checked on 24 December 2026:

- The [labels](https://www.cs.cmu.edu/~mengtial/proj/streaming/) are under the MIT License, copyright 2021 Mengtian (Martin) Li.
- The [images](https://www.argoverse.org/about.html#terms-of-use) are under CC BY-NC-SA 4.0, © 2018-2019 Argo AI, LLC. Use is non-commercial and needs attribution. Identifying people is prohibited.

The project owner accepted those terms on 24 December 2026 for academic use. Images, labels, and per-frame results stay out of Git. Only scores are published.

KITTI Tracking was considered first. It requires registration, which could not be completed, so nothing from KITTI was downloaded.

## Get the files

No account is needed.

| File | Size | Contents |
|---|---|---|
| [Argoverse-HD.zip](https://www.cs.cmu.edu/~mengtial/proj/streaming/dataset/Argoverse-HD.zip?v=1.1) | 17 MB | Labels. SHA-256 `dda9245277092c5da48d00c275d0f2fc1860709a751932aef5bd4e22be9aaf2a` |
| [tracking_val_v1.1.tar.gz](https://s3.amazonaws.com/argoverse/datasets/av1.1/tars/tracking_val_v1.1.tar.gz) | 61 GB | All sensors. Only `ring_front_center` is needed |

## Run and score

Use the application environment. `LABELS` is `Argoverse-HD/annotations/val.json` and `IMAGES` is `argoverse-tracking/val`. The output folder must be new, and `runs/` is ignored by Git.

```bash
python evaluation/tools/argoverse_hd.py run --labels LABELS --images IMAGES --output runs/argoverse_hd/baseline
```

```bash
python evaluation/tools/argoverse_hd.py score --labels LABELS --results runs/argoverse_hd/baseline
```

`run` uses the pipeline's own `YoloByteTrack` class and `configs/roadvision.yaml`, with a new model and tracker for each drive. `run.json` records the commit, model and label checksums, settings, and software versions.

## Scoring rules

These were fixed before any result was seen.

- Boxes match at IoU 0.50. HOTA averages 19 IoU thresholds from 0.05 through 0.95. Counts are pooled over drives.
- The six road-user classes are scored separately. `vehicle` pools cars, buses, and trucks, because COCO calls a pickup a truck.
- 13,182 labels across all eight classes mark crowds. They are not targets, and unmatched predictions mostly inside one are dropped.
- `all` scores every other label. `over_25_px` treats labels 25 pixels tall or less as neither right nor wrong. That limit is KITTI's.

## Limits to state beside any score

- The authors warn that some tracks are split at segment boundaries and that track ids can be noisy. This lowers association scores for any tracker.
- The drives come from two US cities. They do not represent every camera, road, or weather condition.
- Precision and recall describe tracked boxes at the run's detection threshold. They are not average precision.
- The labels have no ego-lane or approach information, so they say nothing about those outputs.

## Check against TrackEval

`crosscheck_trackeval.py` scores the same boxes with `trackeval==1.3.0`, installed in its own environment. TrackEval applies the ignore and size rules itself. Counts must be equal and scores must agree within 1e-9, for each drive and for the total.

```bash
python evaluation/tools/crosscheck_trackeval.py --synthetic
```

Random made-up tracks test the arithmetic only. Repeat the check on real results with `--labels` and `--results`.

Reading TrackEval's source first showed three differences in the older `metrics.py`, now corrected:

- An identity switch after a gap was not counted, so switches could be too low.
- IDF1 counted only the pairs chosen by frame matching, not every overlapping pair.
- HOTA matched each frame on IoU alone, without the whole-sequence track alignment.

Fragments are not compared. TrackEval does not count one when the gap consists only of frames with no predicted box, and we do.

The tracking figures in `development_proxy_metrics.json` were computed before this correction and were not recomputed. They remain proxy output, not accuracy.
