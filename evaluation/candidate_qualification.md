# Provisional test candidates

`rv-seq-01` and `rv-seq-02` passed the suitability check and were prepared with the existing sampler. Both rows use `split=test`. That choice is now frozen in `evaluation/freeze/independent_dataset_freeze.json`. RoadVision has not been run on either file.

Contact sheets, one frame every 100 source frames for the highway and one frame every 10 seconds for the urban file, are at:

- `data/evaluation/prepared/qualification/rv-seq-01-contact.png`
- `data/evaluation/prepared/qualification/rv-seq-02-contact.png`

Those images are gitignored with the rest of `data/evaluation/prepared/`.

## Source qualification

| Check | `rv-seq-01` | `rv-seq-02` |
|---|---|---|
| File | `data/evaluation/raw/comma2k19/b0c9d2329ad1606b_2018-07-27--06-03-57_seg10/video.hevc` | `data/evaluation/raw/commons/dashcam-urban-20130630/Dashcam_Recording_urban.ogv` |
| SHA-256 | `5f3ad3c056dda7fc480e4344ac2199c0320af0cfce52637cbc8885cc004f0e33` | `adc81709b01e3028cffe69039d300ddc74edb385a8afb66b982dd067a7ca4363` |
| Checksum | Matches the catalog and the extraction manifest | Matches the catalog, the Commons SHA-1 `8b215514c5327858056f137ac0ea68cd8c8db1ee`, and the extraction manifest |
| Decoded frames | 1200 | 3601 |
| Resolution | 1164×874 | 1920×1080 |
| Group | `group-comma-280-20180727-060357` | `group-commons-dashcam-urban-29929410` |
| License | Hugging Face card `license: mit`. GitHub `LICENSE` is MIT. Academic Torrents labels the archive MIT. | Commons `LicenseShortName` CC0. http://creativecommons.org/publicdomain/zero/1.0/deed.en. Author Fernost, own work. |
| Camera | Forward road camera. The hood and the lane ahead are in frame. | Forward fisheye dashcam. The hood and the road ahead are in frame. A clock and a telemetry strip are burned in. |
| Detection | Vehicles are identifiable by lamps and, when closer, by body outline. Lane dashes stay visible. Night, headlight glare, windshield droplets, and some softness are `difficulty=difficult` conditions. They are not a reason to drop frames. | Outdoor frames show cars, a bus, and people at junctions. The fisheye and the burned-in strip make edge boxes harder. The garage interior is a poor exhaustive-detection sample and is outside the sampled interval. |
| Ego lane | The driven lane's dashes are visible in the contact sheet, including where glare is strong. Distant vehicles in glare can be `UNDETERMINABLE`. | Marked stretches support `IN_LANE` and `OUT_LANE`. Junctions and the garage exit do not have one continuous ego lane, so those frames are `UNDETERMINABLE` under the protocol. |

The two checksums differ. The groups differ. `rv-seq-01` is route `2018-07-27--06-03-57` segment 10. `rv-seq-05` is route `2018-08-02--08-34-47` segment 40. They are different sessions. They share the comma EON camera platform and the highway 280 corridor. No second copy of either file was prepared.

### Frame rate

`rv-seq-01` is elementary HEVC. OpenCV reports 25 fps on that file. That is the raw-HEVC fallback used when the stream has no timestamps, not the camera clock. The manifest stores 20 Hz, the comma2k19 road-camera rate. Preparation records `fps_source=dataset_nominal` and `container_fps=25`. The nominal duration is 1200/20 = 60.0 seconds. This file's own `frame_times` were not beside the video and were not downloaded.

`rv-seq-02` has a container time base of 1/30. OpenCV reports 30 fps and 3601 frames. `fps_source=container`. The video duration is 120.033 seconds. The burned-in clock reads 2013/06/18 19:40:10 on frame 1 and advances one second per 30 frames through 19:42:10 on frame 3601. Commons `DateTimeOriginal` is 2013-06-30 04:34:07. The pictures are daylight while the burned-in clock says 19:40. Those three dates are unresolved. The container metadata names SUPER and eRightSoft, so this download is a Theora encode of an mp4. It was not re-encoded here. FFmpeg printed three non-keyframe warnings. Frames at those times are intact, and no scene score exceeded 0.20 during acquisition.

## Scene intervals

The highway contact sheet is one continuous night drive. Sampling uses source frames 1–1200. There is no tracking window.

The urban file has three contiguous parts:

| Source frames | Clock on the overlay | What is in frame |
|---|---|---|
| 1–601 | 19:40:10 through 19:40:30 | Parking garage. Frame 601 is still under the exit gate. |
| 631–1065 | 19:40:31 through just before 19:40:45.5 | Exterior ramp and access path. Outdoor, and not yet the marked public road. Frame 631 is the first inspected frame on the ramp. |
| 1066–3601 | 19:40:45.5 through 19:42:10 | Public-road driving, including junctions and a marked multi-lane stretch. Frame 1066 is the first inspected frame on that road. Frame 3601 is still on it. |

The gate crossing itself, frames 602–630, was not inspected frame by frame. The interior holds through frame 601, and the vehicle is on the exterior ramp by frame 631.

The sampled urban timeline is source frames 1066–3601, which is 2536 frames, about 84.5 seconds. That is long enough for six bins of ten detection frames after a 90-frame exclusion. The six-bin rule, the ten-frame quota, the seed `20261122`, and the original source-frame numbers are unchanged. The interval is recorded as `evaluation_start_frame` and `evaluation_end_frame`. An empty pair still means the whole file, which is what `rv-seq-01` and `rv-seq-05` use.

The urban tracking window is source frames 3001–3090. Frame 3001 is 19:41:50 and frame 3090 is 19:41:53. Both show the same marked road and the same lead car, with the lane lines visible. The window was chosen from those pictures. No RoadVision prediction was used. It lies inside bin 5 of the road interval, and that bin still has ten detection frames on either side of it.

## Extraction

| | `rv-seq-01` | `rv-seq-02` |
|---|---|---|
| Detection PNGs | 60 | 60 |
| Tracking PNGs | 0 | 90 |
| Overlap | none | none |
| Timeline | 1–1200 | 1066–3601 |
| Output | `data/evaluation/prepared/rv-seq-01` | `data/evaluation/prepared/rv-seq-02` |

Highway detection frames:

| Bin | Source range | Frames |
|---|---|---|
| 1 | 1–200 | 40, 65, 78, 143, 151, 157, 159, 167, 179, 183 |
| 2 | 201–400 | 225, 262, 272, 309, 312, 328, 335, 336, 354, 378 |
| 3 | 401–600 | 405, 413, 450, 475, 489, 501, 507, 528, 530, 553 |
| 4 | 601–800 | 606, 652, 672, 700, 741, 768, 772, 775, 783, 793 |
| 5 | 801–1000 | 801, 834, 868, 874, 929, 930, 946, 954, 979, 992 |
| 6 | 1001–1200 | 1028, 1083, 1119, 1130, 1139, 1169, 1171, 1177, 1198, 1199 |

Urban detection frames:

| Bin | Source range | Frames |
|---|---|---|
| 1 | 1066–1487 | 1086, 1109, 1158, 1171, 1255, 1309, 1335, 1373, 1383, 1443 |
| 2 | 1488–1910 | 1530, 1564, 1602, 1685, 1693, 1694, 1803, 1809, 1829, 1833 |
| 3 | 1911–2333 | 1929, 1945, 2022, 2037, 2079, 2141, 2153, 2182, 2265, 2320 |
| 4 | 2334–2755 | 2427, 2436, 2452, 2459, 2468, 2506, 2693, 2713, 2733, 2748 |
| 5 | 2756–3178 | 2782, 2827, 2875, 2877, 2909, 2983, 2986, 2994, 3138, 3174 |
| 6 | 3179–3601 | 3215, 3285, 3351, 3352, 3407, 3413, 3443, 3461, 3493, 3503 |

Bin 5 skips 3001–3090. Those 90 frames are the tracking window.

## What still limits a frozen test

- `rv-seq-01` does not hold out a different road or camera from `rv-seq-05`.
- Its 20 Hz duration is the dataset rate, not a timestamp read from this file.
- `rv-seq-02` is a Theora re-encode with a burned-in overlay, and its three recorded dates do not agree.
- The garage boundary is bracketed, not pinned to one frame. The road interval starts at the first inspected public-road frame, 1066.
- The other four sequences are on disk. `rv-seq-04` is a rural road with little traffic, so the shared-corridor limit of `rv-seq-01` remains part of the frozen set.
- The indexes are frozen. RoadVision still has not been run on the test recordings.
