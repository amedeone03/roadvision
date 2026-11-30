#!/usr/bin/env python3
"""Fill unset task-1 attributes from the existing review evidence.

Frames 0–5 are left untouched. A value is written only when the review
file already supports it. Source stays auto. This is model-assisted
bookkeeping, not adjudication and not an exhaustiveness claim.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from annotation_review import (  # noqa: E402
    BACKUP_DIR,
    REVIEW_DIR,
    SPEC_NAMES,
    UNSET,
    attribute_map,
)

TASK_ID = 1
JOB_ID = 1
FRAME_MIN = 6
SHAPE_KEYS = (
    "id", "label_id", "type", "frame", "group", "source", "score",
    "occluded", "outside", "z_order", "rotation", "points", "attributes",
)
CONFIRMED_INSERTS = (
    {
        "points": [659.4, 363.2, 678.1, 381.0],
        "score": 0.277,
        "attributes": {
            "lane_membership": "UNDETERMINABLE",
            "occlusion": "none",
            "truncation": "none",
            "difficulty": "difficult",
        },
    },
    {
        "points": [235.6, 373.7, 278.4, 401.4],
        "score": 0.257,
        "attributes": {
            "lane_membership": "OUT_LANE",
            "occlusion": "none",
            "truncation": "none",
            "difficulty": "difficult",
        },
    },
)


def load_cvat():
    spec = importlib.util.spec_from_file_location(
        "cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(Path("/Users/ameboz/.cvat-local/admin.env"))
    return module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


def supported_values() -> dict[int, dict[str, str]]:
    meta = {int(row["shape_id"]): row for row in csv.DictReader((REVIEW_DIR / "metadata_batch.csv").open())}
    lane = {int(row["shape_id"]): row for row in csv.DictReader((REVIEW_DIR / "lane_review.csv").open())}
    values = {}
    for shape_id, row in meta.items():
        if int(row["cvat_frame"]) < FRAME_MIN:
            continue
        chosen = {}
        if row["occlusion_batch"] == "metadata" and row["proposed_occlusion"] == "none":
            chosen["occlusion"] = "none"
        if row["truncation_batch"] == "metadata" and row["proposed_truncation"] == "none":
            chosen["truncation"] = "none"
        elif row["proposed_truncation"] == "edge":
            chosen["truncation"] = "edge"
        if row["proposed_difficulty"] in {"normal", "difficult"}:
            chosen["difficulty"] = row["proposed_difficulty"]
        lane_row = lane[shape_id]
        proposal = lane_row["proposed_lane_membership"]
        if proposal == "UNDETERMINABLE":
            chosen["lane_membership"] = "UNDETERMINABLE"
        elif proposal == "OUT_LANE" and lane_row["uncertainty"] == "low":
            chosen["lane_membership"] = "OUT_LANE"
        values[shape_id] = chosen
    return values


def apply_shape(shape: dict, chosen: dict[str, str]) -> tuple[dict | None, list[str]]:
    current = attribute_map(shape)
    changes = []
    for name, value in chosen.items():
        if current.get(name) == UNSET:
            changes.append(name)
    if not changes:
        return None, []
    edited = {key: shape[key] for key in SHAPE_KEYS}
    edited["points"] = [float(value) for value in shape["points"]]
    edited["source"] = shape["source"]
    edited["attributes"] = []
    for item in shape["attributes"]:
        name = SPEC_NAMES.get(int(item["spec_id"]))
        value = chosen[name] if name in changes else str(item["value"])
        edited["attributes"].append({"spec_id": int(item["spec_id"]), "value": value})
    if "occlusion" in changes:
        edited["occluded"] = chosen["occlusion"] != "none"
    return edited, changes


def main() -> int:
    proposals = supported_values()
    cvat = load_cvat()
    status, job = cvat.request("GET", f"/api/jobs/{JOB_ID}")
    if status != 200 or job.get("state") == "completed":
        raise SystemExit("job is missing or completed")
    status, before = cvat.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200:
        raise SystemExit(f"annotations HTTP {status}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    backup = BACKUP_DIR / f"task1_annotations_before_assisted_fill_{stamp}.json"
    backup.write_text(json.dumps(before) + "\n")
    by_id = {shape["id"]: shape for shape in before["shapes"]}
    updates = []
    changed_fields = []
    for shape in before["shapes"]:
        if shape["frame"] < FRAME_MIN:
            continue
        edited, changes = apply_shape(shape, proposals.get(shape["id"], {}))
        if edited is None:
            continue
        updates.append(edited)
        for name in changes:
            changed_fields.append({"shape_id": shape["id"], "frame": shape["frame"], "attribute": name, "value": proposals[shape["id"]][name], "label_origin": "model_assisted_pending"})
    status, fresh = cvat.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200 or fresh["shapes"] != before["shapes"]:
        raise SystemExit("annotations changed after the backup; no update was sent")
    if updates:
        status, _patched = cvat.request(
            "PATCH",
            f"/api/tasks/{TASK_ID}/annotations?action=update",
            {"version": before.get("version", 0), "tags": [], "shapes": updates, "tracks": []},
        )
        if status != 200:
            raise SystemExit(f"attribute update failed HTTP {status}")
    status, middle = cvat.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200 or {shape["id"] for shape in middle["shapes"]} != set(by_id):
        raise SystemExit("shape ids changed during the attribute fill")
    for shape in middle["shapes"]:
        previous = by_id[shape["id"]]
        if shape["points"] != previous["points"] or shape["label_id"] != previous["label_id"] or shape["frame"] != previous["frame"] or shape["source"] != previous["source"]:
            raise SystemExit(f"shape {shape['id']} geometry or provenance changed")
        if shape["frame"] < FRAME_MIN and shape["attributes"] != previous["attributes"]:
            raise SystemExit(f"frame {shape['frame']} shape {shape['id']} changed")
    created = []
    existing_points = {tuple(round(float(value), 1) for value in shape["points"]) for shape in middle["shapes"] if shape["frame"] == 5}
    for proposal in CONFIRMED_INSERTS:
        key = tuple(round(value, 1) for value in proposal["points"])
        if key in existing_points:
            continue
        created.append({
            "type": "rectangle",
            "occluded": False,
            "outside": False,
            "z_order": 0,
            "rotation": 0.0,
            "points": proposal["points"],
            "frame": 5,
            "label_id": 3,
            "group": 0,
            "source": "auto",
            "score": proposal["score"],
            "attributes": [
                {"spec_id": spec_id, "value": proposal["attributes"][name]}
                for spec_id, name in ((9, "lane_membership"), (10, "occlusion"), (11, "truncation"), (12, "difficulty"))
            ],
        })
    if created:
        status, _patched = cvat.request(
            "PATCH",
            f"/api/tasks/{TASK_ID}/annotations?action=create",
            {"version": middle.get("version", 0), "tags": [], "shapes": created, "tracks": []},
        )
        if status != 200:
            raise SystemExit(f"insert failed HTTP {status}")
    status, after = cvat.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    status_job, job_after = cvat.request("GET", f"/api/jobs/{JOB_ID}")
    after_path = BACKUP_DIR / f"task1_annotations_after_assisted_fill_{stamp}.json"
    after_path.write_text(json.dumps(after) + "\n")
    record = {
        "stamp": stamp,
        "label_origin": "model_assisted_pending",
        "adjudicated": False,
        "exhaustive": False,
        "backup": str(backup),
        "shapes_before": len(before["shapes"]),
        "shapes_after": len(after["shapes"]),
        "attribute_fields_written": len(changed_fields),
        "shapes_updated": len(updates),
        "inserts": created,
        "fields": changed_fields,
        "job": None if status_job != 200 else f"{job_after.get('stage')}/{job_after.get('state')}",
    }
    record_path = REVIEW_DIR / f"assisted_fill_{stamp}.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n")
    print(f"updated_shapes {len(updates)} fields {len(changed_fields)} inserted {len(created)} shapes {len(after['shapes'])} job {record['job']}")
    print(f"record {record_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
