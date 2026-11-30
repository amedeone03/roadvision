#!/usr/bin/env python3
"""Copy Person A's remaining decisions onto CVAT tasks 11 and 13.

Only a non-empty saved decision is written. A frame receives an
exhaustive_scan tag only when that frame has its own confirmation.
Boxes, classes, track groups, and shape sources are copied through
unchanged. Jobs 12 and 14 are read and then left alone.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))

from subset_remaining_review import CHOICES, SCHEMA  # noqa: E402

DECISIONS_PATH = ROOT / "evaluation" / "development_subset_person_a_remaining.json"
FRAME_MAP_PATH = ROOT / "evaluation" / "development_subset_frame_map.csv"
BACKUP_DIR = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "backups"
ENV_PATH = Path("/Users/ameboz/.cvat-local/admin.env")
PERSON_A = {11: ("detection", 24), 13: ("tracking", 15)}
UNSET = {"", "__undefined__"}
PRESERVE = (
    "id", "label_id", "type", "frame", "group", "source", "score",
    "outside", "z_order", "rotation", "points",
)


def load_frame_rows(path: Path = FRAME_MAP_PATH) -> list[dict]:
    return [row for row in csv.DictReader(path.open()) if row["person"] == "a"]


def validate_document(document: dict, frame_rows: list[dict]) -> list[str]:
    """Return problems. A missing decision is a problem and is not filled in."""

    problems = []
    if document.get("schema") != SCHEMA:
        problems.append("schema")
    if document.get("adjudicated"):
        problems.append("document is marked adjudicated")
    if document.get("label_origin") != "model_assisted_pending":
        problems.append("document origin")
    rows = {(row["role"], int(row["subset_frame"])): row for row in frame_rows}
    seen = set()
    for item in document.get("items", []):
        item_id = item.get("item_id", "")
        if item.get("adjudicated"):
            problems.append(f"{item_id} is marked adjudicated")
        if item.get("label_origin") != "model_assisted_pending":
            problems.append(f"{item_id} origin")
        role = PERSON_A.get(item.get("task_id"), (None,))[0]
        row = rows.get((role, item.get("subset_frame")))
        if row is None or int(row["source_frame"]) != item.get("source_frame") or row["video_id"] != item.get("video_id"):
            problems.append(f"{item_id} does not match the source-frame map")
        if item.get("attribute") == "empty_frame":
            if item.get("decision"):
                problems.append(f"{item_id} has an attribute decision")
            continue
        if item.get("attribute") not in CHOICES or item.get("decision") not in CHOICES[item["attribute"]]:
            problems.append(f"{item_id} has no valid decision")
            continue
        key = (item["task_id"], item["shape_id"], item["attribute"])
        if key in seen:
            problems.append(f"{item_id} is duplicated")
        seen.add(key)
    exhaustiveness = document.get("exhaustiveness") or {}
    expected = set()
    for task_id, (role, count) in PERSON_A.items():
        for frame in range(count):
            key = f"{task_id}:{frame}"
            expected.add(key)
            record = exhaustiveness.get(key)
            mapped = rows.get((role, frame))
            if mapped is None:
                problems.append(f"{key} is not in the frame map")
                continue
            if not record or record.get("confirmed") is not True:
                problems.append(f"{key} has no exhaustive confirmation")
                continue
            if record.get("task_id") != task_id or record.get("subset_frame") != frame:
                problems.append(f"{key} frame identity")
            if record.get("source_frame") != int(mapped["source_frame"]):
                problems.append(f"{key} source frame")
            if record.get("adjudicated"):
                problems.append(f"{key} is marked adjudicated")
            if record.get("review_status") != "annotator_review":
                problems.append(f"{key} is not an annotator review")
    for key in exhaustiveness:
        if key not in expected:
            problems.append(f"{key} is not a development-subset frame")
    return problems


def _chosen(document: dict) -> dict[tuple[int, int], dict[str, str]]:
    chosen: dict[tuple[int, int], dict[str, str]] = {}
    for item in document["items"]:
        if item["attribute"] == "empty_frame" or not item.get("decision"):
            continue
        chosen.setdefault((item["task_id"], item["shape_id"]), {})[item["attribute"]] = item["decision"]
    return chosen


def shape_update(shape: dict, names: dict[int, str], chosen: dict[str, str]) -> dict | None:
    """Return one full shape copy, or None when the live values already match."""

    changed = False
    attributes = []
    for item in shape["attributes"]:
        name = names.get(item["spec_id"], "")
        value = item["value"]
        if name in chosen:
            current = str(value)
            decision = chosen[name]
            if current not in UNSET and current != decision:
                raise ValueError(f"shape {shape['id']} {name} is already {current}")
            if current != decision:
                changed = True
            value = decision
        attributes.append({"spec_id": item["spec_id"], "value": value})
    occluded = bool(shape["occluded"])
    if "occlusion" in chosen:
        wanted = chosen["occlusion"] != "none"
        if occluded != wanted:
            changed = True
            occluded = wanted
    if not changed:
        return None
    updated = {key: shape[key] for key in PRESERVE}
    updated["points"] = list(shape["points"])
    updated["source"] = shape["source"]
    updated["occluded"] = occluded
    updated["attributes"] = attributes
    return updated


def plan_task(document: dict, task_id: int, annotations: dict, names: dict[int, str], tag_label_id: int) -> dict:
    chosen = _chosen(document)
    updates = []
    fields = 0
    for shape in annotations.get("shapes") or []:
        attributes = chosen.get((task_id, shape["id"]))
        if not attributes:
            continue
        edited = shape_update(shape, names, attributes)
        if edited is None:
            continue
        before = {names.get(item["spec_id"], ""): str(item["value"]) for item in shape["attributes"]}
        after = {names.get(item["spec_id"], ""): str(item["value"]) for item in edited["attributes"]}
        fields += sum(1 for name in attributes if before.get(name) != after.get(name))
        if bool(shape["occluded"]) != edited["occluded"]:
            fields += 1
        updates.append(edited)
    existing = {
        tag["frame"]
        for tag in annotations.get("tags") or []
        if tag.get("label_id") == tag_label_id
    }
    tags = []
    for key, record in (document.get("exhaustiveness") or {}).items():
        if record.get("task_id") != task_id or record.get("confirmed") is not True:
            continue
        if record["subset_frame"] in existing:
            continue
        tags.append({
            "frame": record["subset_frame"],
            "label_id": tag_label_id,
            "group": 0,
            "source": "manual",
            "attributes": [],
        })
    return {"updates": updates, "tags": tags, "fields": fields}


def _values(shape: dict) -> dict:
    return {item["spec_id"]: str(item["value"]) for item in shape.get("attributes") or []}


def verify_applied(before: dict, after: dict, updates: list[dict], tags: list[dict]) -> list[str]:
    problems = []
    old = {shape["id"]: shape for shape in before.get("shapes") or []}
    new = {shape["id"]: shape for shape in after.get("shapes") or []}
    if set(old) != set(new) or before.get("tracks") != after.get("tracks"):
        problems.append("shape or track set changed")
        return problems
    edited = {shape["id"]: shape for shape in updates}
    for shape_id, previous in old.items():
        current = new[shape_id]
        for key in PRESERVE:
            if current.get(key) != previous.get(key):
                problems.append(f"shape {shape_id} {key}")
        if shape_id not in edited:
            if _values(current) != _values(previous) or bool(current.get("occluded")) != bool(previous.get("occluded")):
                problems.append(f"shape {shape_id} changed without a decision")
            continue
        expected = edited[shape_id]
        if _values(current) != _values(expected) or bool(current.get("occluded")) != expected["occluded"]:
            problems.append(f"shape {shape_id} attributes")
    old_tags = [(tag.get("frame"), tag.get("label_id"), tag.get("source")) for tag in before.get("tags") or []]
    new_tags = [(tag.get("frame"), tag.get("label_id"), tag.get("source")) for tag in after.get("tags") or []]
    expected_tags = old_tags + [(tag["frame"], tag["label_id"], tag["source"]) for tag in tags]
    if sorted(new_tags) != sorted(expected_tags):
        problems.append("exhaustive tags do not match the confirmed frames")
    return problems


def _client():
    spec = importlib.util.spec_from_file_location("cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(ENV_PATH)
    return module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])


def _label_info(cvat, task_id: int) -> tuple[dict[int, str], int]:
    status, page = cvat.request("GET", f"/api/labels?task_id={task_id}&page_size=20")
    if status != 200:
        raise SystemExit(f"task {task_id} labels HTTP {status}")
    names = {}
    tag_id = None
    for label in page["results"]:
        if label["name"] == "exhaustive_scan":
            tag_id = label["id"]
        for attribute in label.get("attributes", []):
            names[attribute["id"]] = attribute["name"]
    if tag_id is None:
        raise SystemExit(f"task {task_id} has no exhaustive_scan label")
    return names, tag_id


def main() -> int:
    document = json.loads(DECISIONS_PATH.read_text())
    problems = validate_document(document, load_frame_rows())
    attribute_items = [item for item in document["items"] if item["attribute"] != "empty_frame"]
    decided = [item for item in attribute_items if item.get("decision")]
    confirmed = [
        key for key, record in document.get("exhaustiveness", {}).items()
        if record.get("confirmed") is True
    ]
    print(f"attribute decisions {len(decided)} of {len(attribute_items)}")
    print(f"exhaustive confirmations {len(confirmed)} of 39")
    for problem in problems:
        print(f"PROBLEM {problem}")
    if problems:
        print("No CVAT update was sent.")
        return 1
    cvat = _client()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    before = {}
    for task_id in (11, 12, 13, 14):
        status, annotations = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} HTTP {status}")
        before[task_id] = annotations
        (BACKUP_DIR / f"task{task_id}_before_person_a_remaining_sync_{stamp}.json").write_text(
            json.dumps(annotations) + "\n"
        )
    if any(before[task_id]["shapes"] or before[task_id]["tracks"] or before[task_id]["tags"] for task_id in (12, 14)):
        raise SystemExit("Person B jobs are not empty; no update was sent")
    for task_id in (11, 13):
        status, job = cvat.request("GET", f"/api/jobs/{task_id}")
        if status != 200 or job.get("state") == "completed":
            raise SystemExit(f"job {task_id} is missing or completed")
    plans = {}
    label_names = {}
    for task_id in (11, 13):
        names, tag_id = _label_info(cvat, task_id)
        label_names[task_id] = names
        plans[task_id] = plan_task(document, task_id, before[task_id], names, tag_id)
        status, fresh = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200 or fresh["shapes"] != before[task_id]["shapes"] or fresh["tags"] != before[task_id]["tags"]:
            raise SystemExit(f"task {task_id} changed after the backup; no update was sent")
        before[task_id] = fresh
    for task_id in (11, 13):
        plan = plans[task_id]
        if plan["updates"]:
            status, body = cvat.request(
                "PATCH",
                f"/api/tasks/{task_id}/annotations?action=update",
                {"version": before[task_id].get("version", 0), "tags": [], "shapes": plan["updates"], "tracks": []},
            )
            if status != 200:
                raise SystemExit(f"task {task_id} attribute update HTTP {status}: {body}")
        if plan["tags"]:
            status, fresh = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
            if status != 200:
                raise SystemExit(f"task {task_id} re-read HTTP {status}")
            status, body = cvat.request(
                "PATCH",
                f"/api/tasks/{task_id}/annotations?action=create",
                {"version": fresh.get("version", 0), "tags": plan["tags"], "shapes": [], "tracks": []},
            )
            if status != 200:
                raise SystemExit(f"task {task_id} tag create HTTP {status}: {body}")
    failures = []
    for task_id in (11, 13):
        status, after = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200:
            raise SystemExit(f"task {task_id} read-back HTTP {status}")
        (BACKUP_DIR / f"task{task_id}_after_person_a_remaining_sync_{stamp}.json").write_text(json.dumps(after) + "\n")
        failures.extend(f"task {task_id}: {problem}" for problem in verify_applied(before[task_id], after, plans[task_id]["updates"], plans[task_id]["tags"]))
        status, job = cvat.request("GET", f"/api/jobs/{task_id}")
        if status == 200 and job.get("state") == "completed":
            failures.append(f"job {task_id} completed")
    for task_id in (12, 14):
        status, after = cvat.request("GET", f"/api/tasks/{task_id}/annotations")
        if status != 200 or after["shapes"] or after["tracks"] or after["tags"]:
            failures.append(f"task {task_id} changed")
    print(f"updated shapes { {task_id: len(plans[task_id]['updates']) for task_id in plans} }")
    print(f"fields {sum(plans[task_id]['fields'] for task_id in plans)}")
    print(f"exhaustive tags { {task_id: len(plans[task_id]['tags']) for task_id in plans} }")
    print(f"backup {BACKUP_DIR / f'task11_before_person_a_remaining_sync_{stamp}.json'}")
    for failure in failures:
        print(f"PROBLEM {failure}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
