#!/usr/bin/env python3
"""Diagnostic metrics against Person A's model-assisted labels.

The verified scoring gate is not used and is not changed. Test recordings
are not read. The numbers are not ground truth.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from metrics import (  # noqa: E402
    COCO_IOU,
    _match_by_score,
    average_precision,
    count_detections,
    lane_association,
    mean_average_precision,
    mean_hota,
    precision_recall_f1,
    tracking_counts,
)
from person_b_review import shapes_to_rows  # noqa: E402

BANNER = "MODEL-ASSISTED PROXY METRICS — NOT VERIFIED GROUND TRUTH"
REPORT_PATH = ROOT / "evaluation" / "development_proxy_metrics.json"
FRAME_MAP = ROOT / "evaluation" / "development_subset_frame_map.csv"
MANIFEST = ROOT / "evaluation" / "development_subset_manifest.csv"
CONFIG_PATH = ROOT / "configs" / "roadvision.yaml"
ENV_PATH = Path.home() / ".cvat-local/admin.env"
OPERATING_CONFIDENCE = 0.25


def proxy_tables(reference: list[dict], predictions: list[dict], *, role: str, video_id: str) -> dict:
    """Score one recording's frames. The reference origin is preserved in the result."""

    if any(row.get("split") == "test" for row in reference + predictions):
        raise ValueError("a test frame cannot enter the proxy tables")
    if any(row.get("label_origin") == "adjudicated" for row in reference):
        raise ValueError("proxy reference must keep its original origin")
    videos = {row["video_id"] for row in reference + predictions}
    if videos and videos != {video_id}:
        raise ValueError("score one recording at a time")
    operating = [row for row in predictions if float(row["score"]) >= OPERATING_CONFIDENCE]
    reference_boxes = [_metric_box(row) for row in reference]
    operating_boxes = [_metric_box(row) for row in operating]
    ranked_boxes = [_metric_box(row) for row in predictions]
    counts = count_detections(reference_boxes, operating_boxes)
    detection = precision_recall_f1(counts)
    detection.update(counts)
    classes = sorted({row["class_name"] for row in reference})
    detection["ap50"] = {name: average_precision(reference_boxes, ranked_boxes, class_name=name) for name in classes}
    detection["map50_95"] = None if not classes else mean_average_precision(reference_boxes, ranked_boxes, iou_thresholds=COCO_IOU)["map"]
    tracking = None
    if role == "tracking":
        tracking_reference = [row for row in reference_boxes if row.get("track_id")]
        tracking_predicted = [row for row in operating_boxes if row.get("track_id")]
        tracking = tracking_counts(tracking_reference, tracking_predicted)
        tracking["hota_mean"] = mean_hota(tracking_reference, tracking_predicted)
    lane = lane_association(_lane_pairs(reference_boxes, operating_boxes))
    return {
        "banner": BANNER,
        "video_id": video_id,
        "reference_origin": sorted({row.get("label_origin", "") for row in reference}),
        "verified": False,
        "detection": detection,
        "tracking": tracking,
        "lane": lane,
    }


def _metric_box(row: dict) -> dict:
    return {
        "frame": int(row["source_frame"]),
        "class_name": row["class_name"],
        "kind": "object",
        "box": (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])),
        "lane": row.get("lane") or row.get("lane_membership") or "",
        "track_id": str(row.get("track_id", "")),
        "score": float(row.get("score", 0.0)),
    }


def _lane_pairs(reference: list[dict], predictions: list[dict]) -> list[tuple[str, str]]:
    pairs = []
    frames = {row["frame"] for row in reference} | {row["frame"] for row in predictions}
    for frame in frames:
        left = [row for row in reference if row["frame"] == frame]
        right = [row for row in predictions if row["frame"] == frame]
        for left_index, right_index in _match_by_score(left, right, 0.50):
            pairs.append((left[left_index].get("lane", ""), right[right_index].get("lane", "")))
    return pairs


def _frames() -> dict[str, dict[int, dict]]:
    sizes = {(row["role"], int(row["source_frame"])): row for row in csv.DictReader(MANIFEST.open())}
    frames: dict[str, dict[int, dict]] = {}
    for row in csv.DictReader(FRAME_MAP.open()):
        if row["person"] != "a":
            continue
        size = sizes[(row["role"], int(row["source_frame"]))]
        frames.setdefault(row["role"], {})[int(row["subset_frame"])] = {**row, "width": size["width"], "height": size["height"]}
    return frames


def _reference(cvat, frames) -> list[dict]:
    rows = []
    for task_id, role in ((11, "detection"), (13, "tracking")):
        status, page = cvat.request("GET", f"/api/labels?task_id={task_id}&page_size=20")
        if status != 200:
            raise SystemExit(f"task {task_id} labels HTTP {status}")
        labels = {}
        names = {}
        for label in page["results"]:
            labels[label["id"]] = label["name"]
            for attribute in label.get("attributes", []):
                names[attribute["id"]] = attribute["name"]
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        rows.extend(shapes_to_rows(annotations.get("shapes") or [], labels, names, frames[role]))
    return rows


def _new_lane(config):
    from src.lanes.lane_smoother import LaneSmoother
    from src.lanes.temporal_filter import TemporalLaneFilter

    return (
        TemporalLaneFilter(
            max_jump=config.lane_filter.max_jump,
            max_reference_age=config.lane_filter.max_reference_age,
            max_candidate_gap=config.lane_filter.max_candidate_gap,
        ),
        LaneSmoother(alpha=config.lane_smoother.alpha),
    )


def _predict(frame_rows: list[dict]) -> list[dict]:
    sys.path.insert(0, str(ROOT))
    from roadvision.config import load_config
    from roadvision.pipeline import YoloByteTrack, require_device
    from src.association.vehicle_lane import classify_vehicle_lane_conservative
    from src.lanes.lane_detector import detect_lane

    import cv2

    config = load_config(CONFIG_PATH)
    # The published proxy figures belong to this model and input size.
    config = replace(config, detector=replace(config.detector, model_path="yolo11n.pt", image_size=640))
    require_device(config.detector.device)
    grouped: dict[tuple, list[dict]] = {}
    for row in frame_rows:
        grouped.setdefault((row["role"], row["video_id"]), []).append(row)
    predictions = []
    for (role, video_id), rows in grouped.items():
        ordered = sorted(rows, key=lambda row: int(row["source_frame"]))
        detector = None
        lane_filter = None
        smoother = None
        try:
            if role == "tracking":
                detector = YoloByteTrack(config)
                lane_filter, smoother = _new_lane(config)
            for index, frame_row in enumerate(ordered, start=1):
                if role == "detection":
                    if detector is not None:
                        detector.close()
                    detector = YoloByteTrack(config)
                    lane_filter, smoother = _new_lane(config)
                path = frame_row.get("image") or frame_row["relative_path"]
                image = cv2.imread(str(ROOT / path))
                if image is None:
                    raise SystemExit(f"cannot read {path}")
                _polygon, lane_info = detect_lane(image)
                accepted, reason = lane_filter.update(index, lane_info)
                left, right = smoother.update(lane_info, accepted, reason)
                for tracked in detector.track(image):
                    status, _lane_reason, _margin = classify_vehicle_lane_conservative(
                        tracked.bbox,
                        left if accepted else None,
                        right if accepted else None,
                        margin=config.association.lateral_margin,
                    )
                    predictions.append({
                        "role": role,
                        "video_id": video_id,
                        "split": frame_row["split"],
                        "source_frame": int(frame_row["source_frame"]),
                        "class_name": tracked.class_name,
                        "score": tracked.confidence,
                        "x1": tracked.bbox[0], "y1": tracked.bbox[1],
                        "x2": tracked.bbox[2], "y2": tracked.bbox[3],
                        "lane": status,
                        "track_id": tracked.track_id,
                        "label_origin": "roadvision_prediction",
                    })
        finally:
            if detector is not None:
                detector.close()
    return predictions


def _client():
    spec = importlib.util.spec_from_file_location("cvat_local", Path.home() / "cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    return module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


def main() -> int:
    frames = _frames()
    reference = _reference(_client(), frames)
    if any(row["split"] == "test" for row in reference):
        raise SystemExit("the development subset contains a test frame")
    predictions = _predict([row for mapping in frames.values() for row in mapping.values()])
    prediction_path = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "roadvision_proxy_predictions.json"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.write_text(json.dumps(predictions) + "\n")
    tables = []
    groups = {(row["role"], row["video_id"]) for mapping in frames.values() for row in mapping.values()}
    for role, video_id in sorted(groups):
        left = [row for row in reference if row["role"] == role and row["video_id"] == video_id]
        right = [row for row in predictions if row["role"] == role and row["video_id"] == video_id]
        table = proxy_tables(left, right, role=role, video_id=video_id)
        table["role"] = role
        tables.append(table)
    document = {
        "banner": BANNER,
        "verified_development": {"status": "not eligible", "metrics": None},
        "held_out_test": {"status": "not run", "metrics": None},
        "reference": "Person A CVAT tasks 11 and 13, label_origin model_assisted_pending",
        "predictions": prediction_path.relative_to(ROOT).as_posix(),
        "configuration": CONFIG_PATH.relative_to(ROOT).as_posix(),
        "recordings": tables,
    }
    REPORT_PATH.write_text(json.dumps(document, indent=2) + "\n")
    print(BANNER)
    for table in tables:
        detection = table["detection"]
        print(f"{table['role']} {table['video_id']} precision {detection['precision']} recall {detection['recall']} map {detection['map50_95']}")
    print(REPORT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
