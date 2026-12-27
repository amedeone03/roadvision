# Argoverse-HD evaluation

Argoverse-HD gives RoadVision detection and tracking labels that nobody on this project drew. It adds 2D boxes and track ids to the front camera of Argoverse 1.1. We use its validation set: 24 city drives, 15,062 frames at 30 fps, 1920×1200 pixels.

**RoadVision was scored on it on 25 December 2026.** Most vehicle and person boxes it reports are right (precision 0.928 and 0.859), but it misses 61% of the labeled vehicle boxes and 82% of the labeled person boxes. See [Results](#results).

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

Found objects by label height were added after the first 11 drives were scored. That table explains the scores and does not change them.

## Results

All 24 drives and all 15,062 frames were processed. Every number below is in `scores.json`, which the two commands above produce.

Configuration: commit `f85fe9a`, the stock `yolo11n.pt` (SHA-256 `0ebbc80d…`) and `configs/roadvision.yaml` unchanged, so a detection threshold of 0.25 and ByteTrack. Software: Python 3.12.16, PyTorch 2.15.0 on Apple MPS, Ultralytics 8.4.193. Nothing was trained or tuned on these drives.

Rule `all`, every label that is not a crowd:

| Class | HOTA | IDF1 | MOTA | Precision | Recall | Labeled boxes | Labeled tracks |
|---|---|---|---|---|---|---|---|
| vehicle | 0.427 | 0.492 | 0.357 | 0.928 | 0.390 | 166,942 | 1,032 |
| car | 0.401 | 0.468 | 0.308 | 0.854 | 0.376 | 136,312 | 882 |
| bus | 0.582 | 0.611 | 0.436 | 0.915 | 0.483 | 11,330 | 33 |
| truck | 0.183 | 0.169 | 0.043 | 0.616 | 0.135 | 19,300 | 117 |
| person | 0.231 | 0.269 | 0.147 | 0.859 | 0.177 | 31,653 | 259 |
| bicycle | 0.217 | 0.243 | 0.049 | 0.594 | 0.161 | 984 | 10 |
| motorcycle | 0.072 | 0.020 | -0.036 | 0.182 | 0.010 | 960 | 7 |

Rule `over_25_px`:

| Class | HOTA | IDF1 | MOTA | Precision | Recall | Labeled boxes |
|---|---|---|---|---|---|---|
| vehicle | 0.494 | 0.584 | 0.460 | 0.929 | 0.502 | 129,020 |
| car | 0.473 | 0.569 | 0.412 | 0.856 | 0.502 | 101,186 |
| bus | 0.603 | 0.641 | 0.470 | 0.915 | 0.520 | 10,520 |
| truck | 0.193 | 0.185 | 0.048 | 0.616 | 0.151 | 17,314 |
| person | 0.249 | 0.299 | 0.166 | 0.859 | 0.201 | 27,862 |
| bicycle | 0.220 | 0.250 | 0.050 | 0.594 | 0.166 | 952 |
| motorcycle | 0.078 | 0.023 | -0.044 | 0.182 | 0.013 | 797 |

Bicycles and motorcycles have 10 and 7 labeled tracks, too few to draw conclusions from.

### Where it fails

Share of labeled objects found, by label height in pixels:

| Class | Up to 25 | 25 to 50 | 50 to 100 | Over 100 |
|---|---|---|---|---|
| vehicle | 1.0% | 19.1% | 54.2% | 87.0% |
| truck | 0.0% | 0.0% | 10.3% | 32.3% |
| person | 0.0% | 0.8% | 13.4% | 63.5% |

- **Small and distant objects are the main failure.** Vehicles over 100 pixels tall are mostly found, and those under 25 almost never.
- **People are found late.** Below 50 pixels they are almost never reported.
- **Trucks are weak at every size.** Truck recall is 0.135 while the pooled vehicle recall is 0.390. The classes are defined differently (see the scoring rules), so part of this is naming rather than missed vehicles.
- **Drives differ widely.** Vehicle HOTA runs from 0.261 (drive `e9a96218`) to 0.580 (`33737504`). One average does not predict a new recording.

### A lower detection threshold

ByteTrack can use weak detections (0.10 to 0.25) to continue a track, but the 0.25 detection threshold removes them first. The second run used `--confidence 0.10` and changed nothing else. Rule `all`:

| Class | Threshold | HOTA | IDF1 | MOTA | Precision | Recall | False boxes | Identity switches |
|---|---|---|---|---|---|---|---|---|
| vehicle | 0.25 | 0.427 | 0.492 | 0.357 | 0.928 | 0.390 | 5,063 | 530 |
| vehicle | 0.10 | 0.430 | 0.494 | 0.362 | 0.908 | 0.406 | 6,860 | 483 |
| person | 0.25 | 0.231 | 0.269 | 0.147 | 0.859 | 0.177 | 918 | 52 |
| person | 0.10 | 0.235 | 0.277 | 0.142 | 0.809 | 0.188 | 1,410 | 47 |

Vehicle HOTA rose on 19 of 24 drives and fell on 5. The gain is about 0.003, while false boxes rose by 35% for vehicles and 54% for people. That does not justify changing the default, so it stays at 0.25.

## Larger inputs and bigger models

The baseline shrinks each 1920×1200 frame to 640×416 before detection. This comparison asks whether a larger input or a bigger stock YOLO11 model finds more small and distant objects. Nothing is trained.

These rules were written before any of the new runs:

- Every run covers all 24 drives. Only `--model` and `--image-size` change; the 0.25 threshold and ByteTrack settings stay.
- HOTA for vehicles and for people is the main score, because recall alone rewards false boxes. Precision, recall, identity switches and found objects by label height are reported beside it.
- Speed is measured separately with `scripts/benchmark_pipeline.py`, with nothing else running.
- Every configuration that is run is reported, including those that do not help.
- The best configuration is chosen on the same drives that score it, so its score is slightly optimistic. The number of drives that improve is reported too.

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

Random made-up tracks test the arithmetic only. `--labels` and `--results` repeat the check on real results. For the two runs above it compared 4,444 and 4,452 values: 0 disagreements, largest score difference 2.2e-16.

Reading TrackEval's source first showed three differences in the older `metrics.py`, now corrected:

- An identity switch after a gap was not counted, so switches could be too low.
- IDF1 counted only the pairs chosen by frame matching, not every overlapping pair.
- HOTA matched each frame on IoU alone, without the whole-sequence track alignment.

Fragments are not compared. TrackEval does not count one when the gap consists only of frames with no predicted box, and we do.

The tracking figures in `development_proxy_metrics.json` were computed before this correction and were not recomputed. They remain proxy output, not accuracy.
