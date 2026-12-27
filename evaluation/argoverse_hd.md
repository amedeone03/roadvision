# Argoverse-HD evaluation

Argoverse-HD gives RoadVision detection and tracking labels that nobody on this project drew. It adds 2D boxes and track ids to the front camera of Argoverse 1.1. We use its validation set: 24 city drives, 15,062 frames at 30 fps, 1920×1200 pixels.

**RoadVision v2.1 was scored on it on 25 December 2026.** Most vehicle and person boxes it reports are right (precision 0.928 and 0.859), but it misses 61% of the labeled vehicle boxes and 82% of the labeled person boxes. See [Results](#results). [A bigger model with a larger input](#larger-inputs-and-bigger-models), scored on 27 December, misses 43% and 62%. It is now the default.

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
python evaluation/tools/argoverse_hd.py run --labels LABELS --images IMAGES --output runs/argoverse_hd/baseline --model yolo11n.pt --image-size 640
```

```bash
python evaluation/tools/argoverse_hd.py score --labels LABELS --results runs/argoverse_hd/baseline
```

`run` uses the pipeline's own `YoloByteTrack` class and `configs/roadvision.yaml`, with a new model and tracker for each drive. The last two options select the v2.1 model that the first results describe. Without them, the current default runs. `run.json` records the commit, model and label checksums, settings, and software versions.

Add a complete run to the [recorded experiments](experiments/README.md) with `experiments.py add`. GitHub checks the application's settings against those records.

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

### Accuracy

Run on 27 December 2026 at commit `1b9b7eb`, with the same software as the baseline. `yolo11n` at 640 is the published baseline; one drive was repeated at this commit and gave an identical file. Rule `all`, vehicles:

| Model | Input | HOTA | IDF1 | Precision | Recall | False boxes | Identity switches | Drives with higher HOTA |
|---|---|---|---|---|---|---|---|---|
| `yolo11n` | 640 | 0.427 | 0.492 | 0.928 | 0.390 | 5,063 | 530 | baseline |
| `yolo11n` | 960 | 0.489 | 0.573 | 0.931 | 0.487 | 5,996 | 603 | 23 of 24 |
| `yolo11n` | 1280 | 0.520 | 0.611 | 0.934 | 0.551 | 6,490 | 706 | 23 of 24 |
| `yolo11n` | 1600 | 0.538 | 0.630 | 0.920 | 0.585 | 8,500 | 817 | 24 of 24 |
| `yolo11n` | 1920 | 0.546 | 0.637 | 0.910 | 0.606 | 9,967 | 914 | 22 of 24 |
| `yolo11s` | 640 | 0.480 | 0.560 | 0.933 | 0.470 | 5,610 | 622 | 23 of 24 |
| `yolo11s` | 960 | 0.538 | 0.630 | 0.943 | 0.568 | 5,733 | 664 | 24 of 24 |
| `yolo11s` | 1280 | 0.567 | 0.659 | 0.940 | 0.627 | 6,679 | 888 | 24 of 24 |
| `yolo11m` | 640 | 0.528 | 0.616 | 0.956 | 0.534 | 4,148 | 600 | 24 of 24 |
| `yolo11m` | 960 | 0.578 | 0.671 | 0.948 | 0.623 | 5,757 | 710 | 24 of 24 |
| `yolo11m` | 1280 | 0.601 | 0.704 | 0.955 | 0.653 | 5,084 | 587 | 24 of 24 |

People. 21 of the 24 drives have labeled people:

| Model | Input | HOTA | IDF1 | Precision | Recall | False boxes | Identity switches | Drives with higher HOTA |
|---|---|---|---|---|---|---|---|---|
| `yolo11n` | 640 | 0.231 | 0.269 | 0.859 | 0.177 | 918 | 52 | baseline |
| `yolo11n` | 960 | 0.302 | 0.387 | 0.879 | 0.286 | 1,246 | 98 | 18 of 21 |
| `yolo11n` | 1280 | 0.350 | 0.445 | 0.871 | 0.354 | 1,663 | 116 | 19 of 21 |
| `yolo11n` | 1600 | 0.376 | 0.478 | 0.882 | 0.406 | 1,720 | 118 | 19 of 21 |
| `yolo11n` | 1920 | 0.395 | 0.510 | 0.896 | 0.440 | 1,609 | 138 | 19 of 21 |
| `yolo11s` | 640 | 0.297 | 0.375 | 0.837 | 0.274 | 1,694 | 77 | 18 of 21 |
| `yolo11s` | 960 | 0.369 | 0.468 | 0.835 | 0.384 | 2,406 | 113 | 19 of 21 |
| `yolo11s` | 1280 | 0.409 | 0.511 | 0.845 | 0.460 | 2,674 | 129 | 19 of 21 |
| `yolo11m` | 640 | 0.337 | 0.425 | 0.889 | 0.324 | 1,274 | 95 | 18 of 21 |
| `yolo11m` | 960 | 0.418 | 0.527 | 0.907 | 0.450 | 1,460 | 108 | 19 of 21 |
| `yolo11m` | 1280 | 0.437 | 0.552 | 0.935 | 0.469 | 1,040 | 95 | 19 of 21 |

Share of labeled vehicles found, by label height in pixels:

| Model | Input | Up to 25 | 25 to 50 | 50 to 100 | Over 100 |
|---|---|---|---|---|---|
| `yolo11n` | 640 | 1.0% | 19.1% | 54.2% | 87.0% |
| `yolo11n` | 960 | 9.6% | 34.0% | 65.4% | 89.2% |
| `yolo11n` | 1280 | 17.7% | 43.3% | 71.8% | 89.9% |
| `yolo11n` | 1600 | 25.7% | 48.6% | 72.1% | 89.5% |
| `yolo11n` | 1920 | 33.0% | 52.6% | 73.3% | 84.8% |
| `yolo11s` | 640 | 5.6% | 29.7% | 66.6% | 89.9% |
| `yolo11s` | 960 | 16.6% | 44.8% | 75.7% | 92.2% |
| `yolo11s` | 1280 | 26.2% | 53.2% | 79.8% | 92.9% |
| `yolo11m` | 640 | 9.9% | 39.3% | 74.3% | 92.5% |
| `yolo11m` | 960 | 24.8% | 51.9% | 80.5% | 93.4% |
| `yolo11m` | 1280 | 29.3% | 56.7% | 82.9% | 93.1% |

And of labeled people:

| Model | Input | Up to 25 | 25 to 50 | 50 to 100 | Over 100 |
|---|---|---|---|---|---|
| `yolo11n` | 640 | 0.0% | 0.8% | 13.4% | 63.5% |
| `yolo11n` | 960 | 0.0% | 2.4% | 35.8% | 76.2% |
| `yolo11n` | 1280 | 0.1% | 7.2% | 48.6% | 80.0% |
| `yolo11n` | 1600 | 0.6% | 13.7% | 56.7% | 81.1% |
| `yolo11n` | 1920 | 0.9% | 21.0% | 60.2% | 79.5% |
| `yolo11s` | 640 | 0.0% | 1.9% | 31.5% | 78.5% |
| `yolo11s` | 960 | 0.0% | 8.3% | 52.7% | 86.3% |
| `yolo11s` | 1280 | 0.6% | 19.2% | 62.7% | 88.3% |
| `yolo11m` | 640 | 0.0% | 4.0% | 40.2% | 84.8% |
| `yolo11m` | 960 | 0.1% | 17.1% | 61.7% | 89.2% |
| `yolo11m` | 1280 | 0.1% | 20.3% | 64.4% | 88.6% |

### Speed

Medians of five runs of the whole pipeline on an Apple M4, steady rate, 600 frames at 1920×1080. Reports with the spread: [GPU](../docs/benchmarks/2026-12-27-model-size-gpu.md), [CPU](../docs/benchmarks/2026-12-27-model-size-cpu.md). A dash means not measured; `yolo11n` at 1600 and `yolo11s` at 640 were not timed at all.

| Model | Input | GPU (`mps`), FPS | CPU, FPS |
|---|---|---|---|
| `yolo11n` | 640 | 36.7 | 30.2 |
| `yolo11n` | 960 | 32.6 | 20.3 |
| `yolo11n` | 1280 | 26.2 | 13.4 |
| `yolo11n` | 1920 | 18.8 | – |
| `yolo11s` | 960 | 23.6 | 12.5 |
| `yolo11s` | 1280 | 18.2 | – |
| `yolo11m` | 640 | 20.5 | 11.8 |
| `yolo11m` | 960 | 13.1 | – |
| `yolo11m` | 1280 | 8.4 | – |

The Mac changed from mains to battery power during the GPU runs, and 3 of the 25 CPU runs started with less than 85% idle CPU. Nothing was measured on Azure.

### What it shows

- **Both changes help, and they add up.** Vehicle recall goes from 0.390 to 0.653 with `yolo11m` at 1280, at higher precision.
- **`yolo11s` at 960 is the suggested balance.** Vehicle recall is 0.568 and person recall 0.384. It runs at 0.64 times the baseline speed on the GPU and 0.41 times on the CPU. Person precision drops from 0.859 to 0.835.
- **On the CPU, a bigger model beats a larger input at similar cost.** `yolo11s` at 960 is nearly as fast as `yolo11n` at 1280 and scores higher for both classes. It beats `yolo11m` at 640 on HOTA and on speed.
- **The smallest objects are still mostly missed.** No configuration finds more than 33.0% of vehicles, or 0.9% of people, up to 25 pixels tall.
- **Very large inputs have a cost for the nano model.** At 1920 it finds fewer vehicles over 100 pixels tall than the baseline does.

The application now uses `yolo11s` at 960 by default. `ROADVISION_DETECTOR=nano-640` gives the web worker the earlier model, and `--model yolo11n.pt --image-size 640` does so on the command line. These scores were not repeated with TrackEval; the scoring code is unchanged since that check.

### Effect on approach-evidence episodes

No labels exist for these episodes, so this shows what changed, not which result is right. Both models ran on the same two recordings. The reference drive is a video found online whose source is unknown, so it is not published:

| Recording | Model | Tracked boxes | Episodes |
|---|---|---|---|
| Public clip, 600 frames | `yolo11n` at 640 | 836 | 2 |
| Public clip, 600 frames | `yolo11s` at 960 | 1,349 | 3 |
| Reference drive, 1,728 frames | `yolo11n` at 640 | 2,656 | 8 |
| Reference drive, 1,728 frames | `yolo11s` at 960 | 5,258 | 5 |

- Six of the ten earlier episodes still overlap an episode on the same object. The other four, all on the reference drive, are gone.
- In three of those four, the new model tracks the same vehicle but its box does not grow. In the fourth, no growth value is available yet for those frames.
- Two episodes are new. In both, the earlier model tracked the same vehicle but recorded no confirmed episode in those frames.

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
