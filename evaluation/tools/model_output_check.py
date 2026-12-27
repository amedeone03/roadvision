#!/usr/bin/env python3
"""Run the real models on a small test scene and compare with their recorded output.

    python evaluation/tools/model_output_check.py check
    python evaluation/tools/model_output_check.py record

This measures change, not accuracy. The scene has no labels: the reference is
what the same model reported when its accuracy was recorded. It catches a new
library version, or a code change, that alters detections or tracking without
touching the settings that ``experiments.py`` compares.

The scene is one photo from the installed Ultralytics package, a bus and four
people, pasted at six sizes and moved a little in each frame. Nothing is
committed or downloaded for it. The model files are downloaded if missing, and
always checked against the checksum in ``docker/entrypoint-worker.sh``.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path[:0] = [str(TOOLS), str(ROOT)]

from argoverse_hd import GROUPS, _sha256, combine, score_drive, summarize  # noqa: E402
from experiments import ExperimentError, current_settings, model_url  # noqa: E402

REFERENCE = ROOT / "evaluation" / "model_output.json"
PHOTO = "bus.jpg"
PHOTO_SHA256 = "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63"
CANVAS = (1200, 1920)  # height and width, as in Argoverse-HD
PHOTO_HEIGHTS = (1000, 500, 300, 180, 110, 70)
FRAMES = 12
STEP = 5  # pixels to the right in each frame
# Agreement is HOTA between the two outputs, so it covers missing, extra and
# shifted boxes and changed track ids. 1.0 is identical.
MIN_AGREEMENT = 0.98


def scene() -> list:
    """The test frames."""

    import cv2
    import numpy as np
    from ultralytics.utils import ASSETS

    path = Path(ASSETS) / PHOTO
    if _sha256(path) != PHOTO_SHA256:
        raise ExperimentError(f"{PHOTO} in the Ultralytics package has changed; record a new reference")
    photo = cv2.imread(str(path))
    frames = []
    for number in range(FRAMES):
        frame = np.full((*CANVAS, 3), 114, dtype=np.uint8)
        x = 10 + number * STEP
        for height in PHOTO_HEIGHTS:
            width = round(photo.shape[1] * height / photo.shape[0])
            small = cv2.resize(photo, (width, height), interpolation=cv2.INTER_AREA)
            frame[100 : 100 + height, x : x + width] = small
            x += width + 20
        frames.append(frame)
    return frames


def model_file(name: str, sha256: str) -> Path:
    """Return a verified model file. Loading a .pt file can run code."""

    path = ROOT / name
    if not path.is_file():
        print(f"downloading {name}")
        partial = path.with_suffix(".download")
        urllib.request.urlretrieve(model_url(name), partial)
        if _sha256(partial) != sha256:
            partial.unlink()
            raise ExperimentError(f"the downloaded {name} has the wrong checksum")
        partial.replace(path)
    if _sha256(path) != sha256:
        raise ExperimentError(f"{path} has the wrong checksum")
    return path


def model_output(settings: dict, frames: list, device: str = "cpu") -> list[dict]:
    from roadvision.config import load_config
    from roadvision.pipeline import YoloByteTrack

    config = load_config(ROOT / "configs" / "roadvision.yaml")
    path = model_file(settings["model"], settings["model_sha256"])
    config = replace(
        config,
        detector=replace(
            config.detector, model_path=str(path), image_size=settings["image_size"], device=device,
        ),
        tracker=replace(config.tracker, config_path=str(ROOT / config.tracker.config_path)),
    )
    detector = YoloByteTrack(config)
    try:
        return [
            {
                "frame": number,
                "track_id": str(item.track_id),
                "class_name": item.class_name,
                "score": round(item.confidence, 4),
                "box": [round(value, 2) for value in item.bbox],
            }
            for number, frame in enumerate(frames)
            for item in detector.track(frame)
        ]
    finally:
        detector.close()


def agreement(reference: list[dict], output: list[dict]) -> float:
    """HOTA of ``output`` with ``reference`` in the place of labels, over all classes."""

    labels = [{**row, "ignored": False} for row in reference]
    groups = [name for name in GROUPS if name != "vehicle"]  # it repeats car, bus and truck
    return summarize(combine([score_drive(labels, output, group, 0.0) for group in groups]))["hota"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare the models' output with the recorded one.")
    parser.add_argument("command", choices=("check", "record"))
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args(argv)
    try:
        frames = scene()
        settings = {name: item for name, item in current_settings().items() if name != "default"}
        outputs = {name: model_output(item, frames, arguments.device) for name, item in settings.items()}
        if arguments.command == "record":
            import torch
            import ultralytics

            REFERENCE.write_text(json.dumps({
                "about": "Model output on a synthetic scene. Not labels, and not accuracy.",
                "recorded_with": {
                    "torch": torch.__version__, "ultralytics": ultralytics.__version__,
                    "device": arguments.device, "machine": platform.machine(),
                },
                "detectors": {
                    name: {"settings": settings[name], "boxes": rows} for name, rows in outputs.items()
                },
            }, separators=(",", ":")) + "\n", encoding="utf-8")
            print(f"{REFERENCE}: " + ", ".join(f"{name} {len(rows)} boxes" for name, rows in outputs.items()))
            return 0
        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))["detectors"]
        failed = False
        for name, rows in outputs.items():
            if name not in reference or reference[name]["settings"] != settings[name]:
                print(f"FAILED {name}: its settings changed; run the record command and commit the result")
                failed = True
                continue
            value = agreement(reference[name]["boxes"], rows)
            passed = value >= MIN_AGREEMENT
            failed |= not passed
            print(
                f"{'ok' if passed else 'FAILED'} {name}: agreement {value:.4f}, at least {MIN_AGREEMENT} needed; "
                f"{len(rows)} boxes, {len(reference[name]['boxes'])} recorded"
            )
        if failed:
            print("The models no longer behave as recorded. Repeat the Argoverse-HD run before accepting this.")
        return int(failed)
    except (ExperimentError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
