## Summary

RoadVision v2.2 finds more road users, and makes the results easier to review. A larger default model raises vehicle recall from 0.390 to 0.568 on independent labels, at the cost of speed. The web app gets a timeline for jumping to approach-evidence episodes, and there is now a [live demo](https://amedeone03.github.io/roadvision/) with nothing to install.

RoadVision is experimental. It is not a collision-warning system and does not estimate physical time to collision.

## Accuracy

The default detector is now the stock YOLO11s at 960 pixels instead of YOLO11n at 640. Both were scored on Argoverse-HD: 24 city drives and 15,062 frames, with labels that nobody on this project drew. Nothing was trained on these drives.

| Class | Version | Precision | Recall | HOTA | IDF1 |
|---|---|---:|---:|---:|---:|
| Vehicles (car, bus, truck) | v2.2 | 0.943 | 0.568 | 0.538 | 0.630 |
| Vehicles (car, bus, truck) | v2.1 | 0.928 | 0.390 | 0.427 | 0.492 |
| People | v2.2 | 0.835 | 0.384 | 0.369 | 0.468 |
| People | v2.1 | 0.859 | 0.177 | 0.231 | 0.269 |

- **It still misses 43% of labeled vehicle boxes and 62% of labeled person boxes.** Person precision is slightly lower than before.
- The model was chosen from eleven combinations on these same drives, so its scores are slightly optimistic.
- Precision and recall are at IoU 0.50 and the default 0.25 confidence. They are not average precision.
- The v2.1 scores were checked against TrackEval. The new ones use the same scoring code, but that check was not repeated.
- The drives come from two US cities, so the scores do not predict every camera or road.

[All combinations, limits and commands](https://github.com/amedeone03/roadvision/blob/v2.2.0/evaluation/argoverse_hd.md#larger-inputs-and-bigger-models)

## Speed

The new model is slower. Medians of five command-line runs on a 25-second 1080p clip, on an Apple M4, not counting startup:

| Device | v2.1 model | v2.2 model | Relative speed |
|---|---:|---:|---:|
| CPU | 30.2 FPS | 12.5 FPS | 0.41 times |
| GPU | 36.7 FPS | 23.6 FPS | 0.64 times |

Complete web jobs were not timed with the new model. To keep the earlier model and its speed, see the upgrade notes.

[Method, ranges and conditions](https://github.com/amedeone03/roadvision/blob/v2.2.0/evaluation/argoverse_hd.md#speed)

## Web app

- A timeline and a list of approach-evidence episodes under the annotated video. Choosing an episode plays the video from 1.5 seconds before it.
- Filters by vehicle type and track.
- Both also work for jobs that finished before the upgrade.

## Live demo

The [demo](https://amedeone03.github.io/roadvision/) is the app's own results page on one saved run. It has no sign-in or uploads, and analyzes nothing live. The clip is a CC0 time-lapse with number plates blurred, so traffic moves about six times faster than it really did. It illustrates the output and says nothing about accuracy.

## Development

- Each complete accuracy run is [recorded](https://github.com/amedeone03/roadvision/blob/v2.2.0/evaluation/experiments/README.md) with its settings, model checksum, library versions and scores.
- CI fails when a detector in use has no recorded score or a clearly lower one, or when the models' output on a test scene changes. It does not measure accuracy, because the dataset is not on GitHub.
- New command-line option `--image-size` and setting `detector.image_size`.
- The README images and walkthrough now use the CC0 clip, replacing a video of unknown license.

## Upgrade notes

- **Rebuild the API, worker and frontend images together** with `docker compose up -d --build`. Existing jobs and uploads are kept. The worker downloads `yolo11s.pt` on its first start and checks its SHA-256.
- **Web jobs take longer with the new default.** Set `ROADVISION_DETECTOR=nano-640` in `.env` to keep the v2.1 model. The Azure configuration already does, because a 10-minute video might otherwise exceed the one-hour job limit. That is an estimate, not a measurement.
- **On the command line**, `--model yolo11n.pt --image-size 640` selects the v2.1 model.
- **A custom configuration file that sets only `model_path` now runs at 960 pixels.** Add `image_size: 640` under `detector` to keep the earlier input size.
- **Episodes will differ from v2.1 on the same video.** On one test drive the count went from eight to five. No labels exist to say which result is right.

## Known limits

- v2.2 has not been deployed to Azure or measured there. The last version verified there is v2.0.
- The smallest road users are still mostly missed: it finds 16.6% of labeled vehicles up to 25 pixels tall, and none of the people.
- Lane labels and approach-evidence episodes have no independent ground truth, so their accuracy is not measured. The episodes are not validated collision warnings.
- The web app is built for one administrator and one worker on one machine.

**Full changelog:** https://github.com/amedeone03/roadvision/compare/v2.1.0...v2.2.0
