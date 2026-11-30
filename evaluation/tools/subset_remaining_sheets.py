#!/usr/bin/env python3
"""Draw the 39-frame review sheets. Reads CVAT tasks 11 and 13 only."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from subset_remaining_review import (  # noqa: E402
    ACCEPTANCE_PATH,
    FRAME_MAP_PATH,
    REVIEW_DIR,
    build_items,
    load_document,
    save_document,
)

COLORS = (
    (40, 180, 255),
    (80, 220, 80),
    (255, 120, 40),
    (200, 80, 255),
    (80, 80, 255),
    (255, 220, 40),
)


def render(annotations: dict[int, list[dict]], frames: list[dict], flags: list[dict]) -> dict:
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    (REVIEW_DIR / "frames").mkdir(parents=True, exist_ok=True)
    (REVIEW_DIR / "crops").mkdir(parents=True, exist_ok=True)
    items = build_items(
        [shape for group in annotations.values() for shape in group],
        flags,
        frames,
    )
    unresolved = {(item["task_id"], item["shape_id"]) for item in items if item["shape_id"] is not None}
    written = []
    for frame in frames:
        image = _draw_frame(frame, annotations.get(frame["task_id"], []), unresolved)
        name = f"{frame['role']}_{frame['subset_frame']:02d}_source_{frame['source_frame']}.jpg"
        path = REVIEW_DIR / "frames" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        frame["image"] = f"frames/{name}"
        frame["box_count"] = sum(shape["frame"] == frame["subset_frame"] for shape in annotations.get(frame["task_id"], []))
        written.append(frame["image"])
    _contact(
        [frame for frame in frames if frame["role"] == "detection"],
        REVIEW_DIR / "contact_detection.jpg",
        columns=6,
    )
    _contact(
        [frame for frame in frames if frame["role"] == "tracking"],
        REVIEW_DIR / "contact_tracking.jpg",
        columns=5,
    )
    for item in items:
        if item["shape_id"] is None:
            item["crop"] = ""
            continue
        shape = next(
            shape for shape in annotations[item["task_id"]]
            if shape["id"] == item["shape_id"]
        )
        frame = next(frame for frame in frames if frame["task_id"] == item["task_id"] and frame["subset_frame"] == item["subset_frame"])
        crop = _crop(frame, shape, annotations[item["task_id"]])
        name = f"{item['task_id']}_{item['shape_id']}_{item['attribute']}.jpg"
        cv2.imwrite(str(REVIEW_DIR / "crops" / name), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        item["crop"] = f"crops/{name}"
    document = load_document(ROOT / "evaluation" / "development_subset_person_a_remaining.json", items)
    save_document(ROOT / "evaluation" / "development_subset_person_a_remaining.json", document)
    (REVIEW_DIR / "frames.json").write_text(json.dumps(frames, indent=2) + "\n")
    return {"frames": len(frames), "items": len(items), "images": len(written)}


def _draw_frame(frame: dict, shapes: list[dict], unresolved: set[tuple[int, int]]) -> np.ndarray:
    image = cv2.imread(str(ROOT / frame["relative_path"]))
    if image is None:
        raise SystemExit(f"could not read {frame['relative_path']}")
    ordered = sorted(
        [shape for shape in shapes if shape["frame"] == frame["subset_frame"]],
        key=lambda shape: (shape["points"][0], shape["id"]),
    )
    if not ordered:
        cv2.rectangle(image, (0, 0), (image.shape[1], 48), (0, 140, 255), -1)
        cv2.putText(image, "NO EXISTING BOXES", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
    for number, shape in enumerate(ordered, start=1):
        x1, y1, x2, y2 = [int(round(value)) for value in shape["points"]]
        color = COLORS[int(shape.get("group") or number) % len(COLORS)]
        open_item = (frame["task_id"], shape["id"]) in unresolved
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255) if open_item else color, 2)
        label = f"{number}"
        if frame["role"] == "tracking":
            label = f"g{shape.get('group')}"
        badge = (0, 0, 255) if open_item else color
        cv2.rectangle(image, (x1, max(0, y1 - 22)), (x1 + 16 + 14 * len(label), y1), badge, -1)
        cv2.putText(image, label, (x1 + 2, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)
    title = f"{frame['video_id']} source {frame['source_frame']}  task {frame['task_id']} frame {frame['subset_frame']}"
    cv2.rectangle(image, (0, image.shape[0] - 36), (image.shape[1], image.shape[0]), (0, 0, 0), -1)
    cv2.putText(image, title, (12, image.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return image


def _crop(frame: dict, shape: dict, shapes: list[dict]) -> np.ndarray:
    image = cv2.imread(str(ROOT / frame["relative_path"]))
    x1, y1, x2, y2 = [int(round(value)) for value in shape["points"]]
    pad = 80
    height, width = image.shape[:2]
    left, top = max(0, x1 - pad), max(0, y1 - pad)
    right, bottom = min(width, x2 + pad), min(height, y2 + pad)
    crop = image[top:bottom, left:right].copy()
    cv2.rectangle(crop, (x1 - left, y1 - top), (x2 - left, y2 - top), (0, 0, 255), 2)
    for other in shapes:
        if other["id"] == shape["id"] or other["frame"] != shape["frame"]:
            continue
        ox1, oy1, ox2, oy2 = [int(round(value)) for value in other["points"]]
        if ox2 < left or oy2 < top or ox1 > right or oy1 > bottom:
            continue
        cv2.rectangle(crop, (ox1 - left, oy1 - top), (ox2 - left, oy2 - top), (255, 180, 0), 1)
    return crop


def _contact(frames: list[dict], path: Path, columns: int) -> None:
    thumbs = []
    for frame in frames:
        image = cv2.imread(str(REVIEW_DIR / frame["image"]))
        scale = 420 / image.shape[1]
        thumbs.append(cv2.resize(image, (420, int(image.shape[0] * scale))))
    rows = []
    blank = np.zeros_like(thumbs[0])
    while len(thumbs) % columns:
        thumbs.append(blank.copy())
    for start in range(0, len(thumbs), columns):
        rows.append(np.hstack(thumbs[start:start + columns]))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [int(cv2.IMWRITE_JPEG_QUALITY), 85])


def load_live() -> tuple[dict[int, list[dict]], list[dict], list[dict]]:
    spec = importlib.util.spec_from_file_location("cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(Path("/Users/ameboz/.cvat-local/admin.env"))
    cvat = module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])
    annotations = {}
    for task_id in (11, 13):
        status, body = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        for shape in body["shapes"]:
            shape["task_id"] = task_id
        annotations[task_id] = body["shapes"]
    status, other = cvat.request("GET", "/api/tasks/12/annotations")
    status14, other14 = cvat.request("GET", "/api/tasks/14/annotations")
    if other.get("shapes") or other14.get("shapes"):
        raise SystemExit("Person B jobs are no longer empty; sheets were not drawn from them")
    sizes = {
        (row["role"], int(row["source_frame"])): (int(row["width"]), int(row["height"]), row["relative_path"], row["video_id"])
        for row in csv.DictReader((ROOT / "evaluation" / "development_subset_manifest.csv").open())
    }
    frames = []
    for row in csv.DictReader(FRAME_MAP_PATH.open()):
        if row["person"] != "a":
            continue
        width, height, relative, video_id = sizes[(row["role"], int(row["source_frame"]))]
        frames.append({
            "task_id": 11 if row["role"] == "detection" else 13,
            "role": row["role"],
            "subset_frame": int(row["subset_frame"]),
            "source_frame": int(row["source_frame"]),
            "video_id": video_id,
            "width": width,
            "height": height,
            "relative_path": relative,
        })
    flags = json.loads(ACCEPTANCE_PATH.read_text())["uncertain"]
    return annotations, frames, flags


def main() -> int:
    annotations, frames, flags = load_live()
    result = render(annotations, frames, flags)
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
