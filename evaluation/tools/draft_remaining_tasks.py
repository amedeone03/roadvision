#!/usr/bin/env python3
"""Write model-assisted drafts for tasks that do not yet have boxes.

The detector is the same COCO checkpoint and floors used for det-rv-seq-05.
Nothing is imported into CVAT. Test drafts are not scores and are not used
to choose a model.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tracking_draft import link_tracks, track_structure_issues  # noqa: E402

FRAMES = ROOT / "evaluation" / "annotation_task_frames.csv"
WEIGHTS = Path("/Users/ameboz/.cvat-local/weights/yolov8m.pt")
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
FLOOR = 0.35
MIN_SIDE = 16
SKIP_DETECTION = {"det-rv-seq-05"}


def rows() -> list[dict[str, str]]:
    return list(csv.DictReader(FRAMES.open()))


def detect(paths: list[Path]) -> list[list[dict]]:
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    results = model.predict(source=[str(path) for path in paths], conf=FLOOR, verbose=False)
    frames = []
    for result in results:
        boxes = []
        if result.boxes is None:
            frames.append(boxes)
            continue
        for xyxy, cls, score in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist()):
            name = COCO.get(int(cls))
            if name is None:
                continue
            x1, y1, x2, y2 = xyxy
            if min(x2 - x1, y2 - y1) < MIN_SIDE:
                continue
            boxes.append({"class_name": name, "score": round(float(score), 4), "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]})
        frames.append(boxes)
    return frames


def write_detection(task_rows: list[dict[str, str]]) -> dict:
    video_id = task_rows[0]["video_id"]
    out = ROOT / "data" / "evaluation" / "prepared" / video_id / "detection_drafts"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "proposals_pending.csv"
    paths = [ROOT / row["relative_path"] for row in task_rows]
    detected = detect(paths)
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("video_id", "cvat_frame", "source_frame", "class_name", "score", "x1", "y1", "x2", "y2", "label_origin", "evaluable"))
        writer.writeheader()
        count = 0
        for row, boxes in zip(task_rows, detected):
            for box in boxes:
                count += 1
                writer.writerow({
                    "video_id": video_id,
                    "cvat_frame": row["cvat_frame"],
                    "source_frame": row["source_frame"],
                    "class_name": box["class_name"],
                    "score": box["score"],
                    "x1": box["box"][0], "y1": box["box"][1], "x2": box["box"][2], "y2": box["box"][3],
                    "label_origin": "model_assisted_pending",
                    "evaluable": "false",
                })
    return {"task": task_rows[0]["task_id"], "split": task_rows[0]["split"], "boxes": count, "path": str(target)}


def write_tracking(task_rows: list[dict[str, str]]) -> dict:
    video_id = task_rows[0]["video_id"]
    out = ROOT / "data" / "evaluation" / "prepared" / video_id / "tracking_drafts"
    out.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / row["relative_path"] for row in task_rows]
    detected = detect(paths)
    detections = []
    for row, boxes in zip(task_rows, detected):
        for box in boxes:
            detections.append({
                "frame": int(row["cvat_frame"]),
                "source_frame": int(row["source_frame"]),
                "class_name": box["class_name"],
                "score": box["score"],
                "box": tuple(box["box"]),
            })
    linked = link_tracks(detections)
    issues = track_structure_issues(linked)
    target = out / "tracks_pending.csv"
    with target.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("video_id", "cvat_frame", "source_frame", "track_id", "class_name", "score", "x1", "y1", "x2", "y2", "interpolated", "label_origin", "evaluable"))
        writer.writeheader()
        for item in linked:
            writer.writerow({
                "video_id": video_id,
                "cvat_frame": item["frame"],
                "source_frame": item["source_frame"],
                "track_id": item["track_id"],
                "class_name": item["class_name"],
                "score": item["score"],
                "x1": item["box"][0], "y1": item["box"][1], "x2": item["box"][2], "y2": item["box"][3],
                "interpolated": "false",
                "label_origin": "model_assisted_pending",
                "evaluable": "false",
            })
    (out / "structure_issues.txt").write_text("\n".join(issues) + ("\n" if issues else ""))
    return {
        "task": task_rows[0]["task_id"],
        "split": task_rows[0]["split"],
        "boxes": len(linked),
        "tracks": len({item["track_id"] for item in linked}),
        "structure_issues": len(issues),
        "path": str(target),
    }


def main() -> int:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows():
        grouped.setdefault(row["task_id"], []).append(row)
    summary = []
    for task_id, task_rows in grouped.items():
        if task_rows[0]["role"] == "detection" and task_id in SKIP_DETECTION:
            continue
        if task_rows[0]["role"] == "detection":
            summary.append(write_detection(task_rows))
        else:
            summary.append(write_tracking(task_rows))
        print(summary[-1]["task"], summary[-1].get("boxes"))
    record = ROOT / "data" / "evaluation" / "prepared" / "draft_remaining_summary.json"
    record.write_text(json.dumps({"label_origin": "model_assisted_pending", "evaluable": False, "tasks": summary}, indent=2) + "\n")
    print(record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
