"""Score only frames a person has approved.

Model-assisted and interpolated boxes are schema-valid, and they are not
ground truth. An approved frame that still contains one is refused. Test
recordings are refused. This module does not run a model.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from metrics import (  # noqa: E402
    COCO_IOU,
    OPERATING_CONFIDENCE,
    average_precision,
    box_iou,
    count_detections,
    lane_association,
    mean_average_precision,
    mean_hota,
    precision_recall_f1,
    tracking_counts,
    _match_by_score,
)

SCHEMA_PATH = TOOLS / "validate_evaluation.py"
PREDICTION_FIELDS = (
    "frame", "class_name", "confidence", "x1", "y1", "x2", "y2", "track_id", "lane_status",
)
APPROVAL_FIELDS = ("video_id", "frame_index", "exhaustive", "approved", "adjudicator_id")


class ScoreRefusal(Exception):
    """The tables are not eligible for a verified metric."""


def _schema():
    spec = importlib.util.spec_from_file_location("validate_evaluation", SCHEMA_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_predictions(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in PREDICTION_FIELDS if reader.fieldnames is None or name not in reader.fieldnames]
        if missing:
            raise ScoreRefusal(f"predictions are missing columns: {', '.join(missing)}")
        return list(reader)


def score_tables(
    manifest_rows: list[dict[str, str]],
    annotations: list[dict[str, str]],
    predictions: list[dict[str, str]],
    approvals: list[dict[str, str]],
) -> dict:
    """Return the report. Verified metrics stay null when no frame is approved."""

    splits = {row["video_id"]: row["split"] for row in manifest_rows}
    approved = _approved_frames(approvals, splits)
    _refuse_ineligible(annotations, approved)
    _refuse_test_predictions(predictions, annotations, splits, approved)
    eligible_gt = [row for row in annotations if (row["video_id"], int(row["frame_index"])) in approved]
    approved_by_video: dict[str, set[int]] = {}
    for video_id, frame in approved:
        approved_by_video.setdefault(video_id, set()).add(frame)
    videos = {row["video_id"] for row in eligible_gt} | set(approved_by_video)
    if len(videos) > 1:
        raise ScoreRefusal("score one recording at a time so frame numbers cannot collide")
    video_id = next(iter(videos), "")
    frames = approved_by_video.get(video_id, set())
    ranked_pred = []
    operating_pred = []
    for row in predictions:
        frame = int(row["frame"])
        if frame not in frames:
            continue
        ranked_pred.append(row)
        if float(row["confidence"]) >= OPERATING_CONFIDENCE:
            operating_pred.append(row)
    structural = {
        "schema": "passed",
        "annotations": len(annotations),
        "approved_frames": len(approved),
        "ineligible_annotations": len(annotations) - len(eligible_gt),
        "test_evaluation": "not run",
    }
    report = {
        "structural": structural,
        "proxy_diagnostics": {"status": "not computed", "metrics": None},
        "verified_development": {"status": "not eligible", "metrics": None},
        "held_out_test": {"status": "not run", "metrics": None},
    }
    if not approved:
        return report
    gt_boxes = [_ground_truth_box(row) for row in eligible_gt]
    operating_boxes = [_prediction_box(row) for row in operating_pred]
    ranked_boxes = [_prediction_box(row) for row in ranked_pred]
    # Counts use the 0.25 operating point. AP keeps every score on an
    # approved frame. An approved frame with no boxes is exhaustive and empty.
    counts = count_detections(gt_boxes, operating_boxes)
    detection = precision_recall_f1(counts)
    detection.update(counts)
    classes = sorted({item["class_name"] for item in gt_boxes if item.get("kind", "object") == "object"})
    detection["ap50"] = {
        class_name: average_precision(gt_boxes, ranked_boxes, class_name=class_name)
        for class_name in classes
    }
    detection["map50_95"] = mean_average_precision(gt_boxes, ranked_boxes, iou_thresholds=COCO_IOU)["map"]
    visible_predictions = _without_ignored(gt_boxes, operating_boxes)
    tracking_rows_gt = [item for item in gt_boxes if item.get("kind", "object") == "object" and item.get("track_id")]
    tracking_rows_pred = [item for item in visible_predictions if item.get("track_id")]
    tracking = None
    if tracking_rows_gt:
        tracking = tracking_counts(tracking_rows_gt, tracking_rows_pred)
        tracking["hota_mean"] = mean_hota(tracking_rows_gt, tracking_rows_pred)
    lane = lane_association(_lane_pairs(gt_boxes, operating_boxes))
    report["verified_development"] = {
        "status": "eligible",
        "video_id": video_id,
        "frames": sorted(frames),
        "metrics": {"detection": detection, "tracking": tracking, "lane": lane},
    }
    return report


def _approved_frames(approvals: list[dict[str, str]], splits: dict[str, str]) -> set[tuple[str, int]]:
    approved = set()
    for row in approvals:
        video_id = row["video_id"]
        if video_id not in splits:
            raise ScoreRefusal(f"{video_id} is not in the manifest")
        if splits[video_id] == "test":
            raise ScoreRefusal(f"{video_id} is a test recording and cannot be scored here")
        if row["approved"] != "true" or row["exhaustive"] != "true":
            continue
        if not row["adjudicator_id"].strip():
            raise ScoreRefusal(f"{video_id} frame {row['frame_index']} is approved without an adjudicator id")
        approved.add((video_id, int(row["frame_index"])))
    return approved


def _refuse_ineligible(annotations: list[dict[str, str]], approved: set[tuple[str, int]]) -> None:
    for row in annotations:
        key = (row["video_id"], int(row["frame_index"]))
        if key not in approved or row["kind"] == "ignore_region":
            continue
        if row["label_origin"] not in {"manual", "adjudicated"}:
            raise ScoreRefusal(
                f"{row['video_id']} frame {row['frame_index']} is approved but "
                f"{row['annotation_id']} is {row['label_origin']}"
            )


def _refuse_test_predictions(predictions, annotations, splits, approved) -> None:
    frames_by_video: dict[int, set[str]] = {}
    for row in annotations:
        frames_by_video.setdefault(int(row["frame_index"]), set()).add(row["video_id"])
    for video_id, _frame in approved:
        frames_by_video.setdefault(_frame, set()).add(video_id)
    for row in predictions:
        frame = int(row["frame"])
        owners = frames_by_video.get(frame, set())
        if any(splits.get(video_id) == "test" for video_id in owners):
            raise ScoreRefusal(f"prediction on frame {frame} belongs to a test recording")


def _ground_truth_box(row: dict[str, str]) -> dict:
    item = {
        "frame": int(row["frame_index"]),
        "class_name": row["class_name"],
        "kind": row["kind"],
        "box": (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        "lane": row["lane_membership"],
    }
    if row["track_id"].strip():
        item["track_id"] = row["track_id"]
    return item


def _prediction_box(row: dict[str, str]) -> dict:
    return {
        "frame": int(row["frame"]),
        "class_name": row["class_name"],
        "score": float(row["confidence"]),
        "box": (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        "track_id": row["track_id"],
        "lane": row["lane_status"],
    }


def _without_ignored(ground_truth: list[dict], predictions: list[dict]) -> list[dict]:
    """Drop an unmatched prediction that lands on an ignore region."""

    kept = []
    for pred in predictions:
        objects = [
            item for item in ground_truth
            if item["frame"] == pred["frame"] and item.get("kind", "object") == "object"
        ]
        ignores = [
            item for item in ground_truth
            if item["frame"] == pred["frame"] and item.get("kind") == "ignore_region"
        ]
        matched = any(
            item["class_name"] == pred["class_name"] and box_iou(item["box"], pred["box"]) >= 0.50
            for item in objects
        )
        ignored = any(box_iou(pred["box"], item["box"]) >= 0.50 for item in ignores)
        if ignored and not matched:
            continue
        kept.append(pred)
    return kept


def _lane_pairs(ground_truth: list[dict], predictions: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    frames = {item["frame"] for item in ground_truth} | {item["frame"] for item in predictions}
    for frame in frames:
        gt = [item for item in ground_truth if item["frame"] == frame and item.get("kind", "object") == "object"]
        pred = [item for item in predictions if item["frame"] == frame]
        for gt_index, pred_index in _match_by_score(gt, pred, 0.50):
            pairs.append((gt[gt_index].get("lane", ""), pred[pred_index].get("lane", "")))
    return pairs
