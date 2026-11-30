"""Choose the interim development subset without looking at model output.

The rule reads the frozen frame list and the freeze record. It does not
change either file, and it never selects a test recording.
"""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRAMES_PATH = ROOT / "evaluation" / "annotation_task_frames.csv"
FREEZE_PATH = ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json"
MANIFEST_PATH = ROOT / "evaluation" / "development_subset_manifest.csv"

DETECTION_POSITIONS = (0, 10, 20, 30, 40, 50)
TRACKING_LENGTH = 15
FIELDS = (
    "video_id",
    "split",
    "role",
    "source_frame",
    "cvat_frame",
    "relative_path",
    "width",
    "height",
    "selection_rule",
)


def select_development_subset(frame_rows: list[dict[str, str]], sequences: list[dict]) -> list[dict[str, str]]:
    """Return the fixed development rows.

    Detection takes six evenly spaced frames from each train and validation
    recording, using the frozen sample order sorted by source frame.
    Tracking takes the first 15 source frames of the tracking window on the
    lowest train video id that has one.
    """

    allowed = {item["video_id"] for item in sequences if item.get("split") in {"train", "validation"}}
    detection = []
    by_video: dict[str, list[dict[str, str]]] = {}
    for row in frame_rows:
        if row["role"] != "detection" or row["split"] not in {"train", "validation"}:
            continue
        if row["video_id"] not in allowed:
            continue
        by_video.setdefault(row["video_id"], []).append(row)
    for video_id in sorted(by_video):
        ordered = sorted(by_video[video_id], key=lambda item: int(item["source_frame"]))
        if len(ordered) <= DETECTION_POSITIONS[-1]:
            raise ValueError(f"{video_id} does not have {DETECTION_POSITIONS[-1] + 1} detection frames")
        for position in DETECTION_POSITIONS:
            detection.append(_copy(ordered[position], f"detection position {position} of the frozen sample"))
    windows = [
        item for item in sequences
        if item.get("split") == "train" and int(item.get("tracking_end_frame") or 0) > int(item.get("tracking_start_frame") or 0)
    ]
    if not windows:
        raise ValueError("no train tracking window is available")
    window = sorted(windows, key=lambda item: item["video_id"])[0]
    start = int(window["tracking_start_frame"])
    wanted = set(range(start, start + TRACKING_LENGTH))
    tracking = [
        row for row in frame_rows
        if row["video_id"] == window["video_id"] and row["role"] == "tracking" and int(row["source_frame"]) in wanted
    ]
    tracking = sorted(tracking, key=lambda item: int(item["source_frame"]))
    if [int(row["source_frame"]) for row in tracking] != list(wanted):
        raise ValueError("the tracking window is missing a source frame in the first 15")
    rows = detection + [
        _copy(row, f"first {TRACKING_LENGTH} frames of the train tracking window")
        for row in tracking
    ]
    if any(row["split"] == "test" for row in rows):
        raise ValueError("the development subset included a test frame")
    return rows


def _copy(row: dict[str, str], rule: str) -> dict[str, str]:
    return {
        "video_id": row["video_id"],
        "split": row["split"],
        "role": row["role"],
        "source_frame": str(int(row["source_frame"])),
        "cvat_frame": str(int(row["cvat_frame"])),
        "relative_path": row["relative_path"],
        "width": str(int(row["width"])),
        "height": str(int(row["height"])),
        "selection_rule": rule,
    }


def write_manifest(path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    import json

    frames = list(csv.DictReader(FRAMES_PATH.open()))
    sequences = json.loads(FREEZE_PATH.read_text())["sequences"]
    rows = select_development_subset(frames, sequences)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows
