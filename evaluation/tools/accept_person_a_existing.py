#!/usr/bin/env python3
"""Record Person A's acceptance of the existing development-subset boxes.

Geometry, class, source, and track group stay as they are. Missing
attributes are filled only when a structural rule already used for this
dataset supports them. Lane is not inferred from horizontal position.
No exhaustive tag is added, and jobs 12 and 14 are not written.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from metrics import box_iou  # noqa: E402

ENV_PATH = Path("/Users/ameboz/.cvat-local/admin.env")
MAP_PATH = ROOT / "evaluation" / "development_subset_frame_map.csv"
MANIFEST_PATH = ROOT / "evaluation" / "development_subset_manifest.csv"
RECORD_PATH = ROOT / "evaluation" / "development_subset_person_a_acceptance.json"
BACKUP_DIR = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "backups"
NAMES = ("lane_membership", "occlusion", "truncation", "difficulty")
SHAPE_KEYS = (
    "id", "label_id", "type", "frame", "group", "source", "score",
    "occluded", "outside", "z_order", "rotation", "points", "attributes",
)


def client():
    spec = importlib.util.spec_from_file_location("cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    return module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


def frame_size() -> dict[tuple[str, int], tuple[int, int]]:
    sizes_by_source = {
        (row["role"], int(row["source_frame"])): (int(row["width"]), int(row["height"]))
        for row in csv.DictReader(MANIFEST_PATH.open())
    }
    sizes = {}
    for row in csv.DictReader(MAP_PATH.open()):
        if row["person"] != "a":
            continue
        sizes[(row["role"], int(row["subset_frame"]))] = sizes_by_source[(row["role"], int(row["source_frame"]))]
    return sizes


def attribute_names(cvat, task_id: int) -> dict[int, str]:
    status, page = cvat.request("GET", f"/api/labels?task_id={task_id}&page_size=20")
    if status != 200:
        raise SystemExit(f"task {task_id} labels HTTP {status}")
    names = {}
    for label in page["results"]:
        for attribute in label.get("attributes", []):
            names[attribute["id"]] = attribute["name"]
    return names


def current_values(shape: dict, names: dict[int, str]) -> dict[str, str]:
    return {names.get(item["spec_id"], ""): str(item["value"]) for item in shape["attributes"]}


def proposal(shape: dict, others: list[dict], width: int, height: int) -> tuple[dict[str, str], list[str]]:
    x1, y1, x2, y2 = (float(value) for value in shape["points"])
    shorter = min(x2 - x1, y2 - y1)
    margin = min(x1, y1, width - x2, height - y2)
    touches = x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1
    overlap = max((box_iou(tuple(shape["points"]), tuple(other["points"])) for other in others), default=0.0)
    chosen = {}
    flags = []
    if touches:
        chosen["truncation"] = "edge"
    elif margin >= 20:
        chosen["truncation"] = "none"
    else:
        flags.append("truncation_near_border")
    if overlap < 0.15:
        chosen["occlusion"] = "none"
    else:
        flags.append("occlusion_overlap")
    if shorter < 26:
        chosen["difficulty"] = "difficult"
    elif shorter >= 60 and chosen.get("occlusion") == "none" and chosen.get("truncation") == "none":
        chosen["difficulty"] = "normal"
    else:
        flags.append("difficulty_uncertain")
    flags.append("lane_no_supported_evidence")
    return chosen, flags


def edited_shape(shape: dict, names: dict[int, str], chosen: dict[str, str]) -> tuple[dict | None, list[str]]:
    values = current_values(shape, names)
    applied = [name for name, value in chosen.items() if values.get(name) in ("", "__undefined__")]
    if not applied:
        return None, []
    updated = {key: shape[key] for key in SHAPE_KEYS}
    updated["points"] = [float(value) for value in shape["points"]]
    updated["source"] = shape["source"]
    updated["attributes"] = []
    for item in shape["attributes"]:
        name = names.get(item["spec_id"])
        value = chosen[name] if name in applied else item["value"]
        updated["attributes"].append({"spec_id": item["spec_id"], "value": value})
    if "occlusion" in applied and chosen["occlusion"] == "none":
        updated["occluded"] = False
    return updated, applied


def main() -> int:
    cvat = client()
    sizes = frame_size()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    before = {}
    for task_id in (11, 12, 13, 14):
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        before[task_id] = annotations
        (BACKUP_DIR / f"task{task_id}_before_person_a_accept_{stamp}.json").write_text(json.dumps(annotations) + "\n")
    if before[12]["shapes"] or before[12]["tracks"] or before[14]["shapes"] or before[14]["tracks"]:
        raise SystemExit("Person B jobs are not empty; no update was sent")
    updates = {}
    applied_rows = []
    uncertain = []
    for task_id, role in ((11, "detection"), (13, "tracking")):
        names = attribute_names(cvat, task_id)
        by_frame: dict[int, list[dict]] = {}
        for shape in before[task_id]["shapes"]:
            by_frame.setdefault(shape["frame"], []).append(shape)
        task_updates = []
        for shape in before[task_id]["shapes"]:
            others = [other for other in by_frame[shape["frame"]] if other["id"] != shape["id"]]
            width, height = sizes[(role, shape["frame"])]
            chosen, flags = proposal(shape, others, width, height)
            edited, applied = edited_shape(shape, names, chosen)
            values = current_values(shape, names)
            remaining = []
            for name, flag in (
                ("truncation", "truncation_near_border"),
                ("occlusion", "occlusion_overlap"),
                ("difficulty", "difficulty_uncertain"),
                ("lane_membership", "lane_no_supported_evidence"),
            ):
                if flag not in flags:
                    continue
                if name in applied or values.get(name) not in ("", "__undefined__"):
                    continue
                remaining.append(flag)
            if remaining:
                uncertain.append({"task_id": task_id, "shape_id": shape["id"], "frame": shape["frame"], "flags": remaining})
            if edited is None:
                continue
            task_updates.append(edited)
            for name in applied:
                applied_rows.append({"task_id": task_id, "shape_id": shape["id"], "frame": shape["frame"], "attribute": name, "value": chosen[name]})
        updates[task_id] = task_updates
    for task_id in (11, 13):
        status, fresh = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200 or fresh["shapes"] != before[task_id]["shapes"]:
            raise SystemExit(f"task {task_id} changed after the backup; no update was sent")
        if not updates[task_id]:
            continue
        status, body = cvat.request(
            "PATCH",
            f"/api/tasks/{task_id}/annotations?action=update",
            {"version": fresh.get("version", 0), "tags": [], "shapes": updates[task_id], "tracks": []},
        )
        if status != 200:
            raise SystemExit(f"task {task_id} update HTTP {status}: {body}")
    after = {}
    for task_id in (11, 12, 13, 14):
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} read-back HTTP {status}")
        after[task_id] = annotations
    for task_id in (11, 13):
        old = {shape["id"]: shape for shape in before[task_id]["shapes"]}
        new = {shape["id"]: shape for shape in after[task_id]["shapes"]}
        if set(old) != set(new) or after[task_id]["tags"] or after[task_id]["tracks"]:
            raise SystemExit(f"task {task_id} ids, tags, or tracks changed")
        for shape_id, shape in new.items():
            previous = old[shape_id]
            if shape["points"] != previous["points"] or shape["label_id"] != previous["label_id"] or shape["frame"] != previous["frame"] or shape["group"] != previous["group"] or shape["source"] != previous["source"]:
                raise SystemExit(f"task {task_id} shape {shape_id} geometry or provenance changed")
    if after[12]["shapes"] or after[14]["shapes"] or after[12]["tags"] or after[14]["tags"]:
        raise SystemExit("Person B jobs changed")
    record = {
        "decision": "person_a_accept_existing_boxes",
        "annotator_id": "amedeo",
        "timestamp": stamp,
        "tasks": [11, 13],
        "unchanged_tasks": [12, 14],
        "label_origin": "model_assisted_pending",
        "adjudicated": False,
        "exhaustive": False,
        "exhaustive_scan_tags_added": 0,
        "new_shapes": 0,
        "shapes_updated": {str(task_id): len(rows) for task_id, rows in updates.items()},
        "fields_written": applied_rows,
        "uncertain": uncertain,
        "note": "Person A accepted the existing boxes, classes, and track groups. This is not a visual exhaustiveness confirmation and not independent adjudication.",
    }
    RECORD_PATH.write_text(json.dumps(record, indent=2) + "\n")
    print(f"updated { {task_id: len(rows) for task_id, rows in updates.items()} } fields {len(applied_rows)} uncertain {len(uncertain)}")
    print(RECORD_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
