# Phase 1.4 acquisition

This report separates files that were downloaded and measured from candidates that were inspected and declined. No RoadVision prediction was run. The historical drive `rv-historical-01` is not one of these six sequences. All six recordings are frozen in [the freeze record](freeze/independent_dataset_freeze.json). The first two test recordings are in [the candidate report](candidate_qualification.md). The last three recordings are in [the final-sequence report](final_sequences.md).

The sampling rule is unchanged: seed `20261122`, Python's `random.Random`, six timeline bins, ten frames per bin, and tracking-window frames excluded. A recording group stays in one split. Two captures share a group when they are the same continuous drive.

## What was acquired

### `rv-seq-01`, test

| | |
|---|---|
| Video id | `rv-seq-01` |
| Split | test. Frozen in `evaluation/freeze/independent_dataset_freeze.json`. |
| Group | `group-comma-280-20180727-060357` |
| Dataset | comma2k19, the individual file published under `compression_challenge/` on Hugging Face |
| Sequence | `b0c9d2329ad1606b\|2018-07-27--06-03-57` segment 10 |
| URL | https://huggingface.co/datasets/commaai/comma2k19/resolve/main/compression_challenge/b0c9d2329ad1606b%7C2018-07-27--06-03-57/10/video.hevc |
| File | `data/evaluation/raw/comma2k19/b0c9d2329ad1606b_2018-07-27--06-03-57_seg10/video.hevc` |
| Bytes | 37,533,786. The Hugging Face response named the same size. |
| SHA-256 | `5f3ad3c056dda7fc480e4344ac2199c0320af0cfce52637cbc8885cc004f0e33` |
| Decoded frames | 1200 |
| Resolution | 1164×874 |
| Rate | The elementary stream has no timestamps. FFmpeg assigns raw HEVC a 25 fps default, so its 47.96 s duration is 1200/25 and is not the camera clock. The catalog stores 20 Hz because that is the dataset's capture rate and the timestamped sibling from this camera measures 0.05 s per frame. This file's own `frame_times` were not beside the video, and the demo table that holds them was not downloaded. |
| Scene | Night highway. Frames 1, 301, 601, 901, and 1200 are the same forward view, with the same dashboard and moving traffic. No scene score exceeded 0.20. |
| Independence | This route starts on 2018-07-27 at 06:03:57. `rv-seq-05` is route `2018-08-02--08-34-47`. They are different drives under the 60-second rule. Segments 4 and 7 of the July 27 route are the same drive and were not downloaded. The file is still the same RAV4 and the same highway 280 corridor as the train example, so it is a weak test of a different road. |
| License | The Hugging Face dataset card says `license: mit`. The GitHub `LICENSE` is the MIT software license, and Academic Torrents labels the archive MIT. No separate video agreement was found. The file is not committed, because a public road recording can show plates and people. |
| Other files | `compression_challenge/test_video_names.txt` lists 64 names, all from dongle `b0c9d2329ad1606b`. A second name, segment 15 of `2018-07-30--13-03-07`, returned `EntryNotFound`. The remaining names are inside `test_videos.zip` (2,400,369,907 bytes). That archive was not downloaded. comma2k19 contains no urban recording. |

### `rv-seq-02`, test

D²-City on Science Data Bank does not expose a clip without a login, so this urban recording is the accessible replacement. See the blocker below.

| | |
|---|---|
| Video id | `rv-seq-02` |
| Split | test. Frozen in `evaluation/freeze/independent_dataset_freeze.json`. |
| Group | `group-commons-dashcam-urban-29929410` |
| Dataset | Wikimedia Commons, one file |
| Sequence | `File:Dashcam Recording (urban).ogv`, page id 29929410 |
| Page | https://commons.wikimedia.org/wiki/File:Dashcam_Recording_(urban).ogv |
| File | `data/evaluation/raw/commons/dashcam-urban-20130630/Dashcam_Recording_urban.ogv` |
| Bytes | 99,415,326 |
| SHA-256 | `adc81709b01e3028cffe69039d300ddc74edb385a8afb66b982dd067a7ca4363` |
| SHA-1 | `8b215514c5327858056f137ac0ea68cd8c8db1ee`, the same value the Commons API reports for this file |
| Decoded frames | 3601 |
| Resolution | 1920×1080 |
| Rate | 30 fps. The video time base is 1/30, and a full decode reports 120.03 s. The burned-in clock reads 2013/06/18 19:40:10 on frame 0 and 19:42:10 on frame 3600, which is 120 seconds across 3600 frame steps. |
| Continuity | The clock and the pictures advance together: a parking garage, the garage exit, city streets, a signalized junction with people crossing, then a multi-lane urban road. No scene score exceeded 0.20. FFmpeg printed `Broken file, non-keyframe not correctly marked` three times. Frames at about 39 s, 77 s, and 115 s are intact, so the warning did not appear as a cut. |
| Dates | The burned-in date is 2013-06-18. The Commons `DateTimeOriginal` is 2013-06-30 04:34:07. The pictures are daylight while the burned-in clock says 19:40. Those three facts are not reconciled here. |
| Encode | The container names `SUPER` and `eRightSoft` and a source title ending in `.mp4`. The downloaded file is that Theora/Vorbis encode. It was not re-encoded for this project. The camera-original mp4 is not in the download. |
| Scene limit | The opening is a parking garage, not street traffic. Street driving is underway by about 39 seconds. |
| Independence | Different camera, different day, and a different road from every comma2k19 file. It does not belong to `group-comma-280-20180802`. |
| License | Commons `LicenseShortName` is CC0, and the license URL is http://creativecommons.org/publicdomain/zero/1.0/deed.en. The author is named as Fernost, own work. CC0 allows copying and modification. The file is not committed, because the pictures show plates and people. |

### `rv-seq-05`, train

| | |
|---|---|
| Video id | `rv-seq-05` |
| Split | train |
| Group | `group-comma-280-20180802` |
| Dataset | comma2k19 example segment |
| Sequence | `b0c9d2329ad1606b\|2018-08-02--08-34-47` segment 40 |
| URL | https://github.com/commaai/comma2k19/blob/master/Example_1/b0c9d2329ad1606b%7C2018-08-02--08-34-47/40/video.hevc |
| File | `data/evaluation/raw/comma2k19/b0c9d2329ad1606b_2018-08-02--08-34-47_seg40/video.hevc` |
| SHA-256 | `1551393e01bea2dc149d7f01dcbea6e7909f1436b0ddcacf8a3bc5654335cb87` |
| Decoded frames | 1200 |
| Resolution | 1164×874 |
| Rate | 20 Hz. The median gap in `global_pose/frame_times` is 0.05 seconds. The paper states that the road camera is captured at 20 Hz. |
| Span | 59.949 seconds from the first timestamp to the last |
| Scene | The published collection is a commute on California highway 280. Frame 1 is an overcast multi-lane road with vehicles ahead. The other 1,199 frames were not audited for weather changes. |
| License | The repository `LICENSE` is the MIT software license. Academic Torrents labels the dataset archive MIT. No separate video agreement was found. Redistribution is treated as allowed only to the extent that MIT covers the video bytes. The file is not committed, because a public road recording can show plates and people. |

`video_ts.mp4` in the same folder is the same HEVC bitstream with container timestamps set to 20 fps. It is not a pixel re-encode. OpenCV reads that container at 20 fps. The checksum above is the original `.hevc` file.

The schema manifest for this measured file is `evaluation/independent_manifest.csv`. Its tracking window is source frames 400–489, a fixed 90-frame offset, not a window chosen from a model. Detection sampling excludes that window.

## What was acquired for the last three slots

RADIATE and KITTI were not downloaded. The validation and remaining train slots use three Wikimedia Commons files that downloaded without an account. Measurements, licenses, and the rejected rain candidate are in [the final-sequence report](final_sequences.md).

| Id | Split | Group | File |
|---|---|---|---|
| `rv-seq-03` | validation | `group-commons-kose-20211207` | Kose, December 2021, CC BY-SA 4.0 |
| `rv-seq-04` | validation | `group-commons-prapratno-20160417` | Velika Prapratno road, CC BY-SA 4.0, detection only |
| `rv-seq-06` | train | `group-commons-wonju-20200416` | Wonju road driving, CC0 |

## Sources that did not yield a file

- **BDD100K.** The two proposed sequences were removed. The Berkeley portal and the ETH mirror were reported inaccessible, and no BDD clip was downloaded. The earlier license note remains: https://doc.bdd100k.com/license.html allows educational, research, and not-for-profit use with the copyright notice, and the paper's 100k image pack is the frame at the 10th second rather than a continuous sequence.
- **D²-City on Science Data Bank.** https://www.scidb.cn/en/detail?dataSetId=804399692560465920 loads a public description of D²-City and redirects to the dataset page. Its JSON-LD names CC BY 4.0 and DOI https://doi.org/10.11922/sciencedb.00603. The file API `https://www.scidb.cn/api/sdb-dataset-service/dataset/detail/804399692560465920` returns code 20001, `用户未登录` (`User Not Login`). The original host named on the page, https://outreach.didichuxing.com/d2city, returns HTTP 404. No clip list, direct file URL, width, frame rate, or duration was available without an account, so nothing from D²-City was downloaded. The page description says more than 10,000 dashcam videos at 720p or 1080p. That description was not checked against a file.

`evaluation/dataset_manifest.example.csv` remains the quota illustration. It is not a claim that those placeholder files exist.

## Licenses that were checked

- **BDD100K.** https://doc.bdd100k.com/license.html allows use, copy, modification, and distribution for educational, research, and not-for-profit purposes when the copyright notice is kept. Commercial use is limited to BDD and BAIR Commons members. The paper (arXiv:1805.04687v2) states 100,000 videos, about 40 seconds each, 720p, 30 fps, from more than 50,000 rides. The image pack used for detection is the frame at the 10th second. That image is not a continuous sequence. The paper's multiple-object tracking subset is annotated at 5 fps. Those published boxes are not labels under this protocol.
- **comma2k19.** https://github.com/commaai/comma2k19/blob/master/LICENSE is MIT. The Hugging Face card at https://huggingface.co/datasets/commaai/comma2k19 also says `license: mit`. https://academictorrents.com/details/65a2fbc964078aff62076ff4e103f18b951c5ddb labels the archive MIT. The README states 2,019 segments of one minute on a 20 km section of highway 280. The pixel size was measured on the two downloaded files. The paper states 20 Hz capture. Both downloaded files are HEVC.
- **Wikimedia Commons.** The four accepted Commons files, and the rejected Doha file, were downloaded from the URLs returned by the Commons API. Each accepted SHA-1 matches that API record. `rv-seq-02` is CC0. `rv-seq-03` and `rv-seq-04` are CC BY-SA 4.0. `rv-seq-06` is CC0. Attribution for the share-alike files is in the catalog notes.
- **RADIATE.** https://pro.hw.ac.uk/radiate/downloads/ states CC BY-NC-SA 4.0 for non-commercial academic use. https://pro.hw.ac.uk/radiate/doc/dataset/ states a ZED camera at 672×376 and 15 Hz. Published annotations are radar boxes. Camera boxes are described as approximate projections. Frame count of a single rain sequence was not verified.
- **KITTI tracking.** https://www.cvlibs.net/datasets/kitti/eval_tracking.php offers 21 training sequences and 29 test sequences as images. https://www.cvlibs.net/datasets/kitti/raw_data.php states that the raw recordings are synchronized at 10 Hz and stored as PNG files of about 0.5 megapixels. https://www.cvlibs.net/datasets/kitti/terms_of_service.php requires an account and says site material may not be copied without written permission. https://registry.opendata.aws/kitti/ lists CC BY-NC-SA 3.0. Those two statements were not reconciled. Nothing from KITTI was downloaded. Exact width, height, sequence id, and calendar day remain unknown.
- **A2D2 was not selected.** https://a2d2-dataset.github.io/ publishes the data under CC BY-ND 4.0. A no-derivatives term is a poor fit for a benchmark that draws new boxes and may later share them. The files are public on S3, and they were not downloaded.

## Split and leakage

The quota is 2 test, 2 validation, and 2 train. Each of the six rows is one capture and one split. Other segments of the comma2k19 route `b0c9d2329ad1606b|2018-08-02--08-34-47` stay in `group-comma-280-20180802` and therefore in train. Segments 4, 7, and 10 of `b0c9d2329ad1606b|2018-07-27--06-03-57` stay in `group-comma-280-20180727-060357`. That group is not the August 2 group. The four Commons files have four groups and four authors. The local dashcam is `historical` and is outside this quota.

`rv-seq-01` and `rv-seq-02` are the frozen test rows. Do not open RoadVision predictions on them. The July 27 file is a different session from the August 2 train example and uses the same camera platform and the same highway 280 corridor. That shared corridor is recorded in the freeze and did not move either file.

## Tracking windows

The design still asks for four 90-frame windows in total.

| Sequence | Window | Status |
|---|---|---|
| `rv-seq-01` | none | Detection only. The prepared samples use the full 1200 frames. |
| `rv-seq-02` | 3001–3090 | Inside the road interval 1066–3601. The 60 detection frames exclude it. |
| `rv-seq-03` | 1751–1840 | Town street inside the timeline that starts at frame 20. Detection samples exclude it. |
| `rv-seq-04` | none | Detection only. |
| `rv-seq-05` | 400–489 | Assigned as a fixed offset and extracted with the detection samples. |
| `rv-seq-06` | 901–990 | Arterial stretch with a vehicle ahead at the start of the window. Detection samples exclude it. |

## Preparation

Ordered PNG or JPEG folders can be prepared without re-encoding the frames. The folder's frame rate is the rate written on the manifest, because a folder has no clock. Filenames are kept in lexicographic order. The tracking MP4 written beside those frames is only a preview.

The comma example is a video, so it uses the existing video path. `video_ts.mp4` reports 20 fps and 1,200 frames, and preparation wrote `data/evaluation/prepared/rv-seq-05`: 60 detection PNGs, source frames 40 through 1165, and 90 tracking PNGs for source frames 400–489. The two sets do not share a frame. CVAT frame 0 in that tracking clip is source frame 400. The prepared directory is gitignored.

## Readiness for annotation

All six sequences have extracted frames under `data/evaluation/prepared/`. Those directories are gitignored. The splits and indexes are frozen. No accuracy number should be computed until the human labels exist. RoadVision was not run on the test recordings.

## Next actions

1. Decide whether a night recording from the same highway 280 corridor can stand as the held-out highway test. If it cannot, replace `rv-seq-01` before freezing. The 2.4 GB `test_videos.zip` on Hugging Face is more of the same corridor and was not downloaded.
2. Decide whether the Commons urban file is acceptable despite the Theora re-encode, the parking-garage opening, and the unresolved dates.
3. Decide whether `rv-seq-04` is acceptable as a validation detection set even though other vehicles are rare and the road is unmarked.
4. Annotate from `evaluation/phase_1_5_annotation_plan.md`. The first task is `det-rv-seq-05`. Leave the test tasks blind, and do not run RoadVision on them.
