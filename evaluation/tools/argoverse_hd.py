#!/usr/bin/env python3
"""Run RoadVision on Argoverse-HD and score it against the published labels.

The labels were drawn by people outside this project. The dataset stays
outside Git, and nothing here downloads it. ``LABELS`` below is
``Argoverse-HD/annotations/val.json`` and ``IMAGES`` is the folder that
holds one folder per drive.

    python evaluation/tools/argoverse_hd.py run \\
        --labels LABELS --images IMAGES --output runs/argoverse_hd/baseline
    python evaluation/tools/argoverse_hd.py score \\
        --labels LABELS --results runs/argoverse_hd/baseline

``run`` feeds the frames, in order, to the same ``YoloByteTrack`` class the
video pipeline uses, with a new model and tracker for each drive. It uses the
label file only for the frame order. ``score`` needs no model.

Scoring rules, fixed before any result was seen:

- Each class is scored alone at IoU 0.50. ``vehicle`` pools cars, buses, and
  trucks, so calling a pickup a car costs nothing there.
- A label marked ``iscrowd`` or ``ignore`` is not a target. An unmatched
  prediction with more than half its area inside one is dropped.
- ``all`` scores every other label. ``over_25_px`` treats labels 25 pixels
  tall or less as neither right nor wrong, and drops unmatched predictions
  that small. The 25-pixel rule is KITTI's.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from metrics import (  # noqa: E402
    IOU_50,
    _maximize,
    box_iou,
    hota_counts,
    hota_scores,
    precision_recall_f1,
    tracking_counts,
)

CAMERA = "ring_front_center"
GROUPS = {
    "vehicle": ("car", "bus", "truck"),
    "car": ("car",),
    "bus": ("bus",),
    "truck": ("truck",),
    "person": ("person",),
    "bicycle": ("bicycle",),
    "motorcycle": ("motorcycle",),
}
SIZE_RULES = {"all": 0.0, "over_25_px": 25.0}
MAX_IGNORED_SHARE = 0.5
HEIGHT_BANDS = {"up_to_25": 25.0, "25_to_50": 50.0, "50_to_100": 100.0, "over_100": float("inf")}
RESULT_FIELDS = ("frame", "track_id", "class_name", "confidence", "x1", "y1", "x2", "y2")
COUNT_FIELDS = ("tp", "fp", "fn", "identity_switches", "fragmentations", "id_tp")
_EPSILON = 2.220446049250313e-16


class DatasetError(ValueError):
    """The files cannot be scored."""


def read_labels(path: Path) -> dict[str, dict]:
    """Return each drive's image names in order, and its labeled boxes."""

    data = json.loads(path.read_text(encoding="utf-8"))
    class_names = {item["id"]: item["name"] for item in data["categories"]}
    scored = {name for names in GROUPS.values() for name in names}
    missing = scored - set(class_names.values())
    if missing:
        raise DatasetError(f"{path.name} has no category {', '.join(sorted(missing))}")
    drives: dict[str, dict] = {name: {"images": {}, "boxes": []} for name in data["sequences"]}
    images = {}
    for item in data["images"]:
        drive = data["sequences"][item["sid"]]
        images[item["id"]] = (drive, item["fid"])
        drives[drive]["images"][item["fid"]] = item["name"]
    for name, drive in drives.items():
        numbers = sorted(drive["images"])
        if not numbers or numbers != list(range(len(numbers))):
            raise DatasetError(f"{name} does not list consecutive frames starting at 0")
        drive["images"] = [drive["images"][number] for number in numbers]
    seen = set()
    for item in data["annotations"]:
        class_name = class_names[item["category_id"]]
        if class_name not in scored:
            continue
        name, frame = images[item["image_id"]]
        ignored = bool(item.get("iscrowd")) or bool(item.get("ignore"))
        track_id = str(item["track"])
        if not ignored:
            if (name, frame, track_id) in seen:
                raise DatasetError(f"{name} frame {frame}: track {track_id} is labeled twice")
            seen.add((name, frame, track_id))
        x, y, width, height = item["bbox"]
        drives[name]["boxes"].append({
            "frame": frame,
            "track_id": track_id,
            "class_name": class_name,
            "ignored": ignored,
            "box": (float(x), float(y), float(x + width), float(y + height)),
        })
    return drives


def read_results(path: Path, frame_count: int) -> list[dict]:
    """Read one drive's tracked boxes."""

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != RESULT_FIELDS:
            raise DatasetError(f"{path.name} does not have the expected columns")
        rows = [
            {
                "frame": int(row["frame"]),
                "track_id": row["track_id"],
                "class_name": row["class_name"],
                "score": float(row["confidence"]),
                "box": tuple(float(row[side]) for side in ("x1", "y1", "x2", "y2")),
            }
            for row in reader
        ]
    if any(not 0 <= row["frame"] < frame_count for row in rows):
        raise DatasetError(f"{path.name} has a frame outside 0 to {frame_count - 1}")
    if len({(row["frame"], row["track_id"]) for row in rows}) != len(rows):
        raise DatasetError(f"{path.name} repeats a track in one frame")
    return rows


def _share_inside(box: tuple, region: tuple) -> float:
    width = min(box[2], region[2]) - max(box[0], region[0])
    height = min(box[3], region[3]) - max(box[1], region[1])
    area = (box[2] - box[0]) * (box[3] - box[1])
    if width <= 0 or height <= 0 or area <= 0:
        return 0.0
    return width * height / area


def _height(row: dict) -> float:
    return row["box"][3] - row["box"][1]


def _by_frame(rows: list[dict]) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(row["frame"], []).append(row)
    return grouped


def scorable_boxes(
    labels: list[dict], predictions: list[dict], group: str, min_height: float = 0.0,
) -> tuple[list[dict], list[dict]]:
    """Apply the rules above. Return the targets and the kept predictions.

    Every returned box carries the group's name as its class.
    """

    names = GROUPS[group]
    labels_by_frame = _by_frame([row for row in labels if row["class_name"] in names])
    predictions_by_frame = _by_frame([row for row in predictions if row["class_name"] in names])
    targets: list[dict] = []
    kept: list[dict] = []
    for frame in sorted(set(labels_by_frame) | set(predictions_by_frame)):
        objects = [row for row in labels_by_frame.get(frame, []) if not row["ignored"]]
        regions = [row["box"] for row in labels_by_frame.get(frame, []) if row["ignored"]]
        candidates = predictions_by_frame.get(frame, [])
        overlaps = {}
        for left, row in enumerate(objects):
            for right, candidate in enumerate(candidates):
                overlap = box_iou(row["box"], candidate["box"])
                if overlap >= IOU_50 - _EPSILON:
                    overlaps[(left, right)] = overlap
        matched = {right: objects[left] for left, right in _maximize(overlaps)}
        for index, candidate in enumerate(candidates):
            if index in matched:
                keep = _height(matched[index]) > min_height
            else:
                keep = _height(candidate) > min_height and not any(
                    _share_inside(candidate["box"], region) > MAX_IGNORED_SHARE for region in regions
                )
            if keep:
                kept.append({**candidate, "class_name": group})
        targets.extend({**row, "class_name": group} for row in objects if _height(row) > min_height)
    return targets, kept


def score_drive(labels: list[dict], predictions: list[dict], group: str, min_height: float) -> dict:
    """Counts that add across drives."""

    targets, kept = scorable_boxes(labels, predictions, group, min_height)
    counts = tracking_counts(targets, kept)
    return {
        **{name: counts[name] for name in COUNT_FIELDS},
        "ground_truth_boxes": len(targets),
        "predicted_boxes": len(kept),
        "ground_truth_tracks": len({row["track_id"] for row in targets}),
        "hota": hota_counts(targets, kept),
    }


def found_by_height(labels: list[dict], predictions: list[dict], group: str) -> dict[str, dict[str, int]]:
    """Count labeled and found objects in each band of label height, in pixels."""

    counts = {band: {"labeled": 0, "found": 0} for band in HEIGHT_BANDS}
    targets, kept = scorable_boxes(labels, predictions, group)
    kept_by_frame = _by_frame(kept)
    for frame, objects in _by_frame(targets).items():
        overlaps = {}
        for left, row in enumerate(objects):
            for right, candidate in enumerate(kept_by_frame.get(frame, [])):
                overlap = box_iou(row["box"], candidate["box"])
                if overlap >= IOU_50 - _EPSILON:
                    overlaps[(left, right)] = overlap
        found = {left for left, _right in _maximize(overlaps)}
        for index, row in enumerate(objects):
            band = next(name for name, limit in HEIGHT_BANDS.items() if _height(row) <= limit)
            counts[band]["labeled"] += 1
            counts[band]["found"] += index in found
    return counts


def combine(drives: list[dict]) -> dict:
    """Pool counts over drives, as TrackEval does. Scores are not averaged."""

    names = (*COUNT_FIELDS, "ground_truth_boxes", "predicted_boxes", "ground_truth_tracks")
    total = {name: sum(item[name] for item in drives) for name in names}
    total["hota"] = [
        {
            "iou": rows[0]["iou"],
            **{name: sum(row[name] for row in rows) for name in ("tp", "fp", "fn", "ass_sum")},
        }
        for rows in zip(*(item["hota"] for item in drives))
    ]
    return total


def summarize(counts: dict) -> dict:
    """Turn pooled counts into scores. A score with no labeled box is null."""

    truth, predicted = counts["ground_truth_boxes"], counts["predicted_boxes"]
    levels = [hota_scores(row) for row in counts["hota"]]

    def mean(name: str) -> float | None:
        return sum(level[name] for level in levels) / len(levels) if truth else None

    return {
        "hota": mean("hota"),
        "det_a": mean("det_a"),
        "ass_a": mean("ass_a"),
        "idf1": 2 * counts["id_tp"] / (truth + predicted) if truth else None,
        "mota": (counts["tp"] - counts["fp"] - counts["identity_switches"]) / truth if truth else None,
        **precision_recall_f1(counts),
        **{name: value for name, value in counts.items() if name != "hota"},
    }


def _score_one(work: tuple[list[dict], list[dict]]) -> dict:
    labels, predictions = work
    scores = {
        rule: {group: score_drive(labels, predictions, group, height) for group in GROUPS}
        for rule, height in SIZE_RULES.items()
    }
    return {**scores, "by_height": {group: found_by_height(labels, predictions, group) for group in GROUPS}}


def load_run(labels_path: Path, results_dir: Path) -> tuple[dict, dict[str, tuple[list[dict], list[dict]]]]:
    """Return the run record and each drive's labels and predictions."""

    run = json.loads((results_dir / "run.json").read_text(encoding="utf-8"))
    if run["labels_sha256"] != _sha256(labels_path):
        raise DatasetError("the run used a different label file")
    drives = read_labels(labels_path)
    if not run["drives"]:
        raise DatasetError("the run record lists no drives")
    work = {}
    for name, frame_count in sorted(run["drives"].items()):
        if len(drives[name]["images"]) != frame_count:
            raise DatasetError(f"{name} has a different frame count in the labels")
        work[name] = (drives[name]["boxes"], read_results(results_dir / "data" / f"{name}.csv", frame_count))
    return run, work


def score_results(labels_path: Path, results_dir: Path, workers: int = 1) -> dict:
    run, work = load_run(labels_path, results_dir)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            scored = dict(zip(work, pool.map(_score_one, work.values())))
    else:
        scored = {name: _score_one(item) for name, item in work.items()}
    return {
        "dataset": "Argoverse-HD validation, front center camera",
        "reference": "published Argoverse-HD labels",
        "iou_threshold": IOU_50,
        "run": run,
        "scores": {
            rule: {
                group: {
                    "all_drives": summarize(combine([item[rule][group] for item in scored.values()])),
                    "drives": {name: summarize(item[rule][group]) for name, item in scored.items()},
                }
                for group in GROUPS
            }
            for rule in SIZE_RULES
        },
        "found_by_label_height": {
            group: {
                band: {
                    name: sum(item["by_height"][group][band][name] for item in scored.values())
                    for name in ("labeled", "found")
                }
                for band in HEIGHT_BANDS
            }
            for group in GROUPS
        },
    }


def run_drive(paths: list[Path], detector) -> list[tuple]:
    import cv2

    rows = []
    for frame, path in enumerate(paths):
        image = cv2.imread(str(path))
        if image is None:
            raise DatasetError(f"cannot read {path}")
        for item in detector.track(image):
            sides = (f"{value:.4f}" for value in item.bbox)
            rows.append((frame, item.track_id, item.class_name, f"{item.confidence:.6f}", *sides))
    return rows


def set_image_size(detector, size: int | None) -> int:
    """Set the detector's input size and return the size in effect.

    The application has no such setting: it uses the size stored in the model
    file. This changes the loaded model only, so the application stays as it is.
    """

    if size is not None:
        detector._model.overrides["imgsz"] = size
    return detector._model.overrides["imgsz"]


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(arguments: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT))
    import torch
    import ultralytics

    from roadvision.config import load_config, to_mapping, validate_config
    from roadvision.pipeline import YoloByteTrack, require_device

    config = load_config(arguments.config)
    if arguments.confidence is not None:
        config = replace(config, detector=replace(config.detector, confidence=arguments.confidence))
    if arguments.model is not None:
        config = replace(config, detector=replace(config.detector, model_path=str(arguments.model)))
    validate_config(config)
    require_device(config.detector.device)
    drives = read_labels(arguments.labels)
    paths = {
        name: [arguments.images / name / CAMERA / image for image in drives[name]["images"]]
        for name in (arguments.drives or sorted(drives))
    }
    absent = [path for files in paths.values() for path in files if not path.is_file()]
    if absent:
        raise DatasetError(f"{len(absent)} images are missing, starting with {absent[0]}")
    data_dir = arguments.output / "data"
    data_dir.mkdir(parents=True, exist_ok=False)
    for name, files in paths.items():
        detector = YoloByteTrack(config)
        try:
            image_size = set_image_size(detector, arguments.image_size)
            rows = run_drive(files, detector)
        finally:
            detector.close()
        with (data_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(RESULT_FIELDS)
            writer.writerows(rows)
        print(f"{name}: {len(files)} frames, {len(rows)} boxes", flush=True)
    record = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "labels_sha256": _sha256(arguments.labels),
        "model_sha256": _sha256(Path(config.detector.model_path)),
        "tracker_sha256": _sha256(Path(config.tracker.config_path)),
        "detector": to_mapping(config)["detector"],
        "image_size": image_size,
        "tracker": Path(config.tracker.config_path).read_text(encoding="utf-8").splitlines(),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "machine": platform.machine(),
        "drives": {name: len(files) for name, files in paths.items()},
    }
    # Written last, so a stopped run cannot be scored as a complete one.
    (arguments.output / "run.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def print_scores(report: dict) -> None:
    columns = ("hota", "idf1", "mota", "precision", "recall")
    for rule, groups in report["scores"].items():
        print(f"{rule}: {', '.join(columns)}, labeled boxes")
        for group, scores in groups.items():
            total = scores["all_drives"]
            values = "  ".join("  -  " if total[name] is None else f"{total[name]:.3f}" for name in columns)
            print(f"  {group:<11}{values}  {total['ground_truth_boxes']}")
    print("found / labeled objects by label height in pixels")
    for group, bands in report["found_by_label_height"].items():
        print(f"  {group:<11}" + "  ".join(f"{band} {item['found']}/{item['labeled']}" for band, item in bands.items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score RoadVision on Argoverse-HD.")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="track the image sequences")
    run_parser.add_argument("--labels", type=Path, required=True)
    run_parser.add_argument("--images", type=Path, required=True, help="holds one folder per drive")
    run_parser.add_argument("--output", type=Path, required=True, help="a new folder for the results")
    run_parser.add_argument("--config", type=Path, default=ROOT / "configs" / "roadvision.yaml")
    run_parser.add_argument("--confidence", type=float, help="override the detection threshold")
    run_parser.add_argument("--model", type=Path, help="override the model file")
    run_parser.add_argument("--image-size", type=int, help="override the longer side of the model input, in pixels")
    run_parser.add_argument("--drives", nargs="+", help="default is every labeled drive")
    score_parser = commands.add_parser("score", help="score a finished run")
    score_parser.add_argument("--labels", type=Path, required=True)
    score_parser.add_argument("--results", type=Path, required=True, help="the run's output folder")
    score_parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args(argv)
    try:
        if arguments.command == "run":
            run(arguments)
        else:
            report = score_results(arguments.labels, arguments.results, arguments.workers)
            path = arguments.results / "scores.json"
            path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print_scores(report)
            print(path)
    except (DatasetError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
