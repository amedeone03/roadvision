#!/usr/bin/env python3
"""Create an automated second pass for CVAT tasks 12 and 14.

The boxes come from YOLOv8m and the images. Person A's annotations and
RoadVision's predictions are not inputs. The pass is source=auto. It is
not a person, not an exhaustive scan, and not adjudication.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from metrics import box_iou  # noqa: E402

WEIGHTS = Path.home() / ".cvat-local/weights/yolov8m.pt"
FRAME_MAP = ROOT / "evaluation" / "development_subset_frame_map.csv"
MANIFEST = ROOT / "evaluation" / "development_subset_manifest.csv"
PROVENANCE_PATH = ROOT / "evaluation" / "development_subset_automated_second_pass.json"
PREDICTIONS = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "automated_second_pass"
BACKUP_DIR = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "backups"
ENV_PATH = Path.home() / ".cvat-local/admin.env"
COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
CLASSES = [0, 1, 2, 3, 5, 7]
CONFIDENCE = 0.35
MIN_SIDE = 16
TASKS = {12: "detection", 14: "tracking"}
ORIGIN = "automated_second_pass"


def propose_attributes(box: tuple[float, float, float, float], others: list[tuple[float, float, float, float]], width: int, height: int) -> tuple[dict[str, str], list[str]]:
    """Fill attributes a geometric rule can support. Lane is not inferred from position."""

    x1, y1, x2, y2 = box
    shorter = min(x2 - x1, y2 - y1)
    margin = min(x1, y1, width - x2, height - y2)
    touches = x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1
    overlap = max((box_iou(box, other) for other in others), default=0.0)
    values = {"lane_membership": "UNDETERMINABLE"}
    unresolved = ["lane_no_independent_evidence"]
    if touches:
        values["truncation"] = "edge"
    elif margin >= 20:
        values["truncation"] = "none"
    else:
        unresolved.append("truncation_near_border")
    if overlap < 0.15:
        values["occlusion"] = "none"
    else:
        unresolved.append("occlusion_overlap")
    if shorter < 26:
        values["difficulty"] = "difficult"
    elif shorter >= 60 and values.get("occlusion") == "none" and values.get("truncation") == "none":
        values["difficulty"] = "normal"
    else:
        unresolved.append("difficulty_uncertain")
    return values, unresolved


def _frames() -> dict[str, list[dict]]:
    sizes = {(row["role"], int(row["source_frame"])): row for row in csv.DictReader(MANIFEST.open())}
    grouped = {"detection": [], "tracking": []}
    for row in csv.DictReader(FRAME_MAP.open()):
        if row["person"] != "b":
            continue
        size = sizes[(row["role"], int(row["source_frame"]))]
        grouped[row["role"]].append({**row, "width": int(size["width"]), "height": int(size["height"])})
    for role in grouped:
        grouped[role].sort(key=lambda row: int(row["subset_frame"]))
    return grouped


def _detect(model, path: Path, *, track: bool) -> list[dict]:
    kwargs = {"source": str(path), "conf": CONFIDENCE, "classes": CLASSES, "device": "mps", "verbose": False}
    result = model.track(persist=True, tracker="bytetrack.yaml", **kwargs)[0] if track else model.predict(**kwargs)[0]
    boxes = []
    if result.boxes is None:
        return boxes
    identities = result.boxes.id.int().tolist() if result.boxes.id is not None else [None] * len(result.boxes)
    for xyxy, cls, score, identity in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist(), identities):
        name = COCO.get(int(cls))
        if name is None:
            continue
        x1, y1, x2, y2 = xyxy
        if min(x2 - x1, y2 - y1) < MIN_SIDE:
            continue
        boxes.append({
            "class_name": name,
            "score": round(float(score), 4),
            "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "track_id": None if identity is None else int(identity),
        })
    return boxes


def build_predictions(frames: dict[str, list[dict]]) -> list[dict]:
    from ultralytics import YOLO

    detector = YOLO(str(WEIGHTS))
    rows = []
    for frame in frames["detection"]:
        for box in _detect(detector, ROOT / frame["relative_path"], track=False):
            rows.append({**_base(frame), **box, "track_id": 0})
    tracker = YOLO(str(WEIGHTS))
    next_id = 1
    for frame in frames["tracking"]:
        for box in _detect(tracker, ROOT / frame["relative_path"], track=True):
            identity = box["track_id"]
            assigned = identity is not None
            if not assigned:
                identity = 1000 + next_id
                next_id += 1
            rows.append({**_base(frame), **box, "track_id": identity, "tracker_assigned": assigned})
    return rows


def _base(frame: dict) -> dict:
    return {
        "role": frame["role"],
        "subset_frame": int(frame["subset_frame"]),
        "video_id": frame["video_id"],
        "split": frame["split"],
        "source_frame": int(frame["source_frame"]),
        "width": frame["width"],
        "height": frame["height"],
        "image": frame["relative_path"],
    }


def with_attributes(rows: list[dict]) -> list[dict]:
    by_frame: dict[tuple, list[dict]] = {}
    for row in rows:
        by_frame.setdefault((row["role"], row["subset_frame"]), []).append(row)
    annotated = []
    for row in rows:
        others = [
            tuple(other["box"])
            for other in by_frame[(row["role"], row["subset_frame"])]
            if other is not row
        ]
        values, unresolved = propose_attributes(tuple(row["box"]), others, row["width"], row["height"])
        copy = dict(row)
        copy["attributes"] = values
        copy["unresolved"] = unresolved
        copy["label_origin"] = ORIGIN
        copy["adjudicated"] = False
        annotated.append(copy)
    return annotated


def _client():
    spec = importlib.util.spec_from_file_location("cvat_local", Path.home() / "cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    return module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


def _labels(cvat, task_id: int) -> dict[str, dict]:
    status, page = cvat.request("GET", f"/api/labels?task_id={task_id}&page_size=20")
    if status != 200:
        raise SystemExit(f"task {task_id} labels HTTP {status}")
    return {label["name"]: label for label in page["results"]}


def _shapes(rows: list[dict], labels: dict[str, dict], role: str) -> list[dict]:
    shapes = []
    for row in rows:
        if row["role"] != role:
            continue
        label = labels[row["class_name"]]
        values = row["attributes"]
        shapes.append({
            "type": "rectangle",
            "occluded": False,
            "outside": False,
            "z_order": 0,
            "rotation": 0.0,
            "points": [float(value) for value in row["box"]],
            "frame": row["subset_frame"],
            "label_id": label["id"],
            "group": int(row["track_id"]) if role == "tracking" else 0,
            "source": "auto",
            "score": float(row["score"]),
            "attributes": [
                {"spec_id": spec["id"], "value": values.get(spec["name"], "__undefined__")}
                for spec in label.get("attributes", [])
            ],
        })
    return shapes


def main() -> int:
    if not WEIGHTS.is_file():
        raise SystemExit(f"missing weights {WEIGHTS}")
    frames = _frames()
    rows = with_attributes(build_predictions(frames))
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    prediction_path = PREDICTIONS / "predictions.json"
    prediction_path.write_text(json.dumps(rows) + "\n")
    cvat = _client()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    before = {}
    for task_id in (11, 12, 13, 14):
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        before[task_id] = annotations
        (BACKUP_DIR / f"task{task_id}_before_automated_second_pass_{stamp}.json").write_text(json.dumps(annotations) + "\n")
    for task_id in (12, 14):
        if before[task_id]["shapes"] or before[task_id]["tracks"] or before[task_id]["tags"]:
            raise SystemExit(f"task {task_id} is not an empty automated workspace; no update was sent")
    for task_id, role in TASKS.items():
        labels = _labels(cvat, task_id)
        shapes = _shapes(rows, labels, role)
        status, fresh = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200 or fresh["shapes"] or fresh["tags"]:
            raise SystemExit(f"task {task_id} changed after the backup; no update was sent")
        status, body = cvat.request(
            "PATCH",
            f"/api/tasks/{task_id}/annotations?action=create",
            {"version": fresh.get("version", 0), "tags": [], "shapes": shapes, "tracks": []},
        )
        if status != 200:
            raise SystemExit(f"task {task_id} import HTTP {status}: {body}")
    after = {}
    for task_id in (11, 12, 13, 14):
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} read-back HTTP {status}")
        after[task_id] = annotations
    for task_id in (11, 13):
        if after[task_id]["shapes"] != before[task_id]["shapes"] or after[task_id]["tags"] != before[task_id]["tags"]:
            raise SystemExit(f"task {task_id} changed")
    for task_id in (12, 14):
        if after[task_id]["tags"] or after[task_id]["tracks"]:
            raise SystemExit(f"task {task_id} gained tags or tracks")
        if any(shape.get("source") != "auto" for shape in after[task_id]["shapes"]):
            raise SystemExit(f"task {task_id} has a shape that is not auto")
    import ultralytics
    provenance = {
        "label_origin": ORIGIN,
        "reviewer": None,
        "adjudicated": False,
        "exhaustive": False,
        "exhaustive_scan_tags_added": 0,
        "model": "yolov8m",
        "weights": f"~/{WEIGHTS.relative_to(Path.home()).as_posix()}",
        "weights_sha256": hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
        "ultralytics": ultralytics.__version__,
        "confidence": CONFIDENCE,
        "classes": CLASSES,
        "minimum_side_px": MIN_SIDE,
        "device": "mps",
        "tracker": "ultralytics bytetrack.yaml",
        "independent_of": "RoadVision yolo11n.pt and Person A annotations",
        "timestamp": stamp,
        "tasks": {"detection": 12, "tracking": 14},
        "unchanged_tasks": [11, 13],
        "boxes": {role: sum(row["role"] == role for row in rows) for role in ("detection", "tracking")},
        "unresolved": {name: sum(name in row["unresolved"] for row in rows) for name in ("lane_no_independent_evidence", "occlusion_overlap", "truncation_near_border", "difficulty_uncertain")},
        "predictions": prediction_path.relative_to(ROOT).as_posix(),
        "empty_backup": (BACKUP_DIR.relative_to(ROOT) / f"task12_before_automated_second_pass_{stamp}.json").as_posix(),
        "note": "This pass is an automated second annotator. Restore the empty backup before a human uses jobs 12 and 14.",
    }
    PROVENANCE_PATH.write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps({"boxes": provenance["boxes"], "unresolved": provenance["unresolved"]}, indent=2))
    print(PROVENANCE_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
