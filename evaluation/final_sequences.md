# Final three sequences

`rv-seq-03`, `rv-seq-04`, and `rv-seq-06` were downloaded, measured, and prepared. Their assigned splits were kept: validation, validation, and train. `rv-seq-01`, `rv-seq-02`, and `rv-seq-05` were not changed. The six-sequence set is frozen in `evaluation/freeze/independent_dataset_freeze.json`. A later proxy run on the 39-frame development subset is recorded in `development_proxy_metrics.json`. It is not a held-out benchmark, and the test recordings were not used.

Probe frames used for the visual check are under `data/evaluation/prepared/qualification/final3/`. That directory is gitignored.

## Sources

| Id | File | Author | License | Commons SHA-1 |
|---|---|---|---|---|
| `rv-seq-03` | [Dashcam video of driving through Kose in December 2021.webm](https://commons.wikimedia.org/wiki/File:Dashcam_video_of_driving_through_Kose_in_December_2021.webm) | Sillerkiil, own work, `DateTimeOriginal` 2021-12-07 | CC BY-SA 4.0 | `f2f76ba7c84abbdd61d3bbf66611e17a5bccd72c` |
| `rv-seq-04` | [Cesta za V. Prapratnu 01935.webm](https://commons.wikimedia.org/wiki/File:Cesta_za_V._Prapratnu_01935.webm) | Quahadi, own work, `DateTimeOriginal` 2016-04-17 | CC BY-SA 4.0 | `f5c06e7b322a983ac29a181fc7ba90d8ba09a30e` |
| `rv-seq-06` | [2020-04-16 원주시 도로주행.webm](https://commons.wikimedia.org/wiki/File:2020-04-16_%EC%9B%90%EC%A3%BC%EC%8B%9C_%EB%8F%84%EB%A1%9C%EC%A3%BC%ED%96%89.webm) | Choi Kwang-mo, own work, `DateTimeOriginal` 2020-04-16 | CC0 1.0 | `8b1f67ba6860432ef590b211dc890d6a40697a0f` |

Each SHA-1 matches the Commons API record for that file. The SHA-256 values in the catalog were computed on the downloaded bytes. CC BY-SA requires attribution and share-alike if a derivative is redistributed. None of the video files, extracted frames, or annotations are committed. Plates and people are visible.

## Measurements

| Check | `rv-seq-03` | `rv-seq-04` | `rv-seq-06` |
|---|---|---|---|
| Local file | `data/evaluation/raw/commons/kose-20211207/Dashcam_video_of_driving_through_Kose_in_December_2021.webm` | `data/evaluation/raw/commons/prapratno-20160417/Cesta_za_V_Prapratnu_01935.webm` | `data/evaluation/raw/commons/wonju-20200416/2020-04-16_wonju_road.webm` |
| SHA-256 | `30f709e658e6383e9855656332bc247f6b270f27e2597581b6158524700ff49f` | `e04bf50c4e870c001a9e85573850799662a7148fb0b075931223bc20d0826542` | `b4db87354dacb055f84b701048ecf0829678bb95f53197f9a5055ff54d0fe4ff` |
| Codec | VP8 | VP8 | VP9 |
| Resolution | 1920×1080 | 1280×720 | 1920×1080 |
| Container rate | 25 fps | 29.97003 fps | 24 fps |
| Manifest rate | 25 | 29.97 | 24 |
| `fps_source` | container | container | container |
| Decoded frames | 3664 | 13349 | 4378 |
| Duration | 146.56 s | 445.41 s | 182.42 s |
| Scene score above 0.35 | none after the opening | none | one hit at 0.04 s only |
| Group | `group-commons-kose-20211207` | `group-commons-prapratno-20160417` | `group-commons-wonju-20200416` |

The six checksums differ. The six groups differ. No comma2k19 segment was reused, and Fernost's second daylight file was not used beside `rv-seq-02`.

## What the pictures show

`rv-seq-03` is a forward dashcam on a snowy road, then a town street with parked and distant vehicles. Frames 1–18 are black. Frame 20 is the same road and is still dark, so the sampled timeline starts at source frame 20 and ends at 3664. Snow on the shoulders is the adverse-weather content. It is not rain. The 90-frame tracking window is source frames 1751–1840, the town street. That choice was made by looking at frames 1751 and 1841. A detector was not run.

`rv-seq-04` is a forward view along a local road, with the hood in frame and no dashcam overlay. The file description says the road runs from Oskorušno toward Velika Prapratno. Sampled frames show a winding rural road, a guardrail, and almost no other vehicles. Lane markings are absent in those frames, so ego-lane membership will often be `UNDETERMINABLE`. The file is detection only. It is a different camera and a different road from the other five recordings. It is a weak exhaustive-detection sample because traffic is sparse. That limit is recorded here rather than filled with a different file.

`rv-seq-06` is a FineVu LX3000 forward dashcam on an urban arterial, with lane markings, several vehicles, and a tunnel near the end. The 90-frame tracking window is source frames 901–990. Frame 901 shows a lead vehicle and marked lanes. Frame 990 is the same road a few seconds later. Continuity is the scene-change check plus those pictures. The burned-in clock was not used as the time base: the overlay is small, and readings from the sample frames do not form a reliable second-by-second series.

## Rejected candidates

These files were downloaded or inspected and were not given a slot.

| File | Why it was not used |
|---|---|
| [Driving under rain - Doha, Qatar.webm](https://commons.wikimedia.org/wiki/File:Driving_under_rain_-_Doha,_Qatar.webm) | CC BY 3.0, credited to a YouTube upload. SHA-1 `3ebeed73ef6ca317ded4b2653c14d2d3f0d09c79` matches. 640×360, 30 fps, 5392 frames. Night rain, and the vehicles are mostly unidentifiable lamp clusters. |
| Transmission Gully Motorway driving in fog 132042.mpg | 6.09 s and 352×288. Too short and too small for 60 detection frames. |
| Dashcam film.webm | The file description says it is a fake dashcam test. |
| RADIATE and KITTI | Still behind a form or an account, with the KITTI terms conflict unresolved. They were not downloaded. |

## Extraction

Seed `20261122`, six bins, ten frames per bin. Tracking windows are excluded from detection samples. Source-frame indexes are the original indexes.

| Id | Detection frames | Tracking frames | Timeline | Overlap |
|---|---|---|---|---|
| `rv-seq-03` | 60, source 90–3648 | 90, source 1751–1840 | 20–3664 | none |
| `rv-seq-04` | 60, source 125–13056 | 0 | 1–13349 | none |
| `rv-seq-06` | 60, source 50–4107 | 90, source 901–990 | 1–4378 | none |

The tracking indexes are contiguous. CVAT frame 0 is source frame 1751 for `rv-seq-03` and source frame 901 for `rv-seq-06`. Output is `data/evaluation/prepared/<video_id>/`, with `extraction_manifest.csv` and `source_metadata.json`. The tracking MP4 is a preview.

Across all six prepared sequences there are 360 detection frames and four 90-frame tracking windows: `rv-seq-02`, `rv-seq-03`, `rv-seq-05`, and `rv-seq-06`.

## Freeze

The retained assignments are frozen. `rv-seq-01` and `rv-seq-05` still share the comma camera and highway 280, and `rv-seq-04` still has little traffic. Those limits are recorded in `evaluation/dataset_limitations.md`. They did not move a recording to another split. RoadVision has not been run on the test recordings.
