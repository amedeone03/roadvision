"""Structural checks for annotation rows and the frozen dataset record.

A passing check does not mean a frame was exhaustively labeled or that a
model-assisted box has been adjudicated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FREEZE_PATH = ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json"
LABELS_PATH = ROOT / "evaluation" / "schemas" / "labels.json"

SET_ATTRIBUTES = ("occlusion", "truncation", "difficulty", "lane_membership")


def _load_labels() -> dict:
    return json.loads(LABELS_PATH.read_text())


def box_issues(row: dict, *, width: int, height: int, labels: dict | None = None) -> list[str]:
    labels = labels if labels is not None else _load_labels()
    where = f"{row.get('video_id', '')} frame {row.get('frame')} id {row.get('id', row.get('annotation_id', ''))}"
    issues = []
    kind = row.get("kind", "object")
    try:
        x1, y1, x2, y2 = (float(row[key]) for key in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        return [f"{where}: box coordinates are missing"]
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        issues.append(f"{where}: box {(x1, y1, x2, y2)} is outside {width}x{height}")
    if kind == "ignore_region":
        return issues
    class_name = row.get("class_name")
    if class_name not in labels["classes"]:
        issues.append(f"{where}: class {class_name!r} is not in the schema")
    for name in SET_ATTRIBUTES:
        value = row.get(name)
        if value in (None, "", "__undefined__"):
            issues.append(f"{where}: {name} is missing")
            continue
        allowed = labels[name]
        if value not in allowed:
            issues.append(f"{where}: {name} {value!r} is not in the schema")
    origin = row.get("label_origin")
    if origin is not None and origin not in labels["label_origins"]:
        issues.append(f"{where}: label_origin {origin!r} is not in the schema")
    occlusion = row.get("occlusion")
    occluded = row.get("occluded")
    if occlusion == "none" and occluded is True:
        issues.append(f"{where}: occlusion none conflicts with the occluded checkbox")
    if occlusion in {"partial", "heavy"} and occluded is False:
        issues.append(f"{where}: occlusion {occlusion} requires the occluded checkbox")
    shorter = min(x2 - x1, y2 - y1)
    if shorter < 16 and kind == "object":
        issues.append(f"{where}: shorter side {shorter:.1f} is under 16 px")
    return issues


def duplicate_issues(rows: list[dict], *, iou_threshold: float = 0.50) -> list[str]:
    from metrics import box_iou

    issues = []
    by_frame: dict[tuple, list[dict]] = {}
    for row in rows:
        if row.get("kind", "object") != "object":
            continue
        by_frame.setdefault((row.get("video_id"), row.get("frame")), []).append(row)
    for group in by_frame.values():
        for index, left in enumerate(group):
            for right in group[index + 1:]:
                if left.get("class_name") != right.get("class_name"):
                    continue
                overlap = box_iou(
                    (float(left["x1"]), float(left["y1"]), float(left["x2"]), float(left["y2"])),
                    (float(right["x1"]), float(right["y1"]), float(right["x2"]), float(right["y2"])),
                )
                if overlap >= iou_threshold:
                    issues.append(
                        f"frame {left.get('frame')}: {left.get('id')} and {right.get('id')} overlap {overlap:.2f}"
                    )
    return issues


def freeze_issues(freeze_path: Path = FREEZE_PATH) -> list[str]:
    """Check the freeze record against the files it names. Missing local media is reported, not invented."""

    record = json.loads(freeze_path.read_text())
    issues = []
    if record.get("freeze_id") != "independent-0.1.0-freeze-1":
        issues.append("freeze id changed")
    if record.get("status") != "frozen":
        issues.append("freeze status is not frozen")
    integrity = record["integrity"]
    named = {
        "evaluation/independent_manifest.csv": integrity["independent_manifest_sha256"],
        "evaluation/acquisition_catalog.csv": integrity["acquisition_catalog_sha256"],
        "evaluation/schemas/labels.json": integrity["labels_schema_sha256"],
    }
    for relative, expected in named.items():
        path = ROOT / relative
        if not path.is_file():
            issues.append(f"missing {relative}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            issues.append(f"{relative} hash does not match the freeze")
    for video_id, expected in integrity["extraction_manifest_sha256"].items():
        path = ROOT / "data" / "evaluation" / "prepared" / video_id / "extraction_manifest.csv"
        if not path.is_file():
            issues.append(f"missing extraction manifest {video_id}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            issues.append(f"{video_id} extraction manifest hash does not match the freeze")
    splits = {}
    for sequence in record.get("sequences", []):
        video_id = sequence.get("video_id")
        split = sequence.get("split")
        if video_id in splits and splits[video_id] != split:
            issues.append(f"{video_id} has two splits")
        splits[video_id] = split
    test_ids = {video_id for video_id, split in splits.items() if split == "test"}
    train_ids = {video_id for video_id, split in splits.items() if split == "train"}
    if test_ids & train_ids:
        issues.append("a recording is in both train and test")
    return issues


def evaluable(row: dict) -> bool:
    """True only for origins the protocol allows into a scored metric."""

    return row.get("label_origin") in {"manual", "adjudicated"} and row.get("exhaustive") is True
