"""Group the remaining Person A attributes and record explicit decisions.

Approving an attribute does not confirm that a frame was fully inspected.
The decision file starts blank. Suggestions are not decisions.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ACCEPTANCE_PATH = ROOT / "evaluation" / "development_subset_person_a_acceptance.json"
FRAME_MAP_PATH = ROOT / "evaluation" / "development_subset_frame_map.csv"
DECISIONS_PATH = ROOT / "evaluation" / "development_subset_person_a_remaining.json"
REVIEW_DIR = ROOT / "data" / "evaluation" / "prepared" / "development_subset" / "review"

CHOICES = {
    "lane_membership": ("IN_LANE", "OUT_LANE", "UNDETERMINABLE"),
    "occlusion": ("none", "partial", "heavy"),
    "truncation": ("none", "edge"),
    "difficulty": ("normal", "difficult"),
}
SCHEMA = "roadvision-subset-person-a-remaining-1"


def classify_item(flag: str, box: tuple[float, float, float, float], width: int, height: int) -> tuple[str, str]:
    """Return a review group and a suggestion. A suggestion is not a decision.

    Lane is never given a suggestion. Horizontal position is not evidence.
    """

    x1, y1, x2, y2 = box
    shorter = min(x2 - x1, y2 - y1)
    margin = min(x1, y1, width - x2, height - y2)
    if flag == "lane_no_supported_evidence":
        return "individual_lane", ""
    if flag == "occlusion_overlap":
        return "individual_occlusion", ""
    if flag == "truncation_near_border":
        if margin >= 10:
            return "batch_truncation_none", "none"
        return "individual_truncation", ""
    if flag == "difficulty_uncertain":
        if shorter < 40:
            return "batch_small_difficult", "difficult"
        return "individual_difficulty", ""
    raise ValueError(f"unknown flag {flag}")


def build_items(shapes: list[dict], flags: list[dict], frames: list[dict]) -> list[dict]:
    """One row per unresolved attribute, plus one row per empty detection frame."""

    flagged = {(row["task_id"], row["shape_id"]): row["flags"] for row in flags}
    by_frame: dict[tuple[int, int], list[dict]] = {}
    items = []
    numbers: dict[tuple[int, int], dict[int, int]] = {}
    for shape in shapes:
        key = (shape["task_id"], shape["frame"])
        by_frame.setdefault(key, []).append(shape)
    for key, group in by_frame.items():
        ordered = sorted(group, key=lambda shape: (shape["points"][0], shape["id"]))
        numbers[key] = {shape["id"]: index for index, shape in enumerate(ordered, start=1)}
    frame_by_key = {(frame["task_id"], frame["subset_frame"]): frame for frame in frames}
    for shape in shapes:
        for flag in flagged.get((shape["task_id"], shape["id"]), []):
            frame = frame_by_key[(shape["task_id"], shape["frame"])]
            group, suggestion = classify_item(flag, tuple(shape["points"]), frame["width"], frame["height"])
            attribute = {
                "lane_no_supported_evidence": "lane_membership",
                "occlusion_overlap": "occlusion",
                "truncation_near_border": "truncation",
                "difficulty_uncertain": "difficulty",
            }[flag]
            items.append({
                "item_id": f"{shape['task_id']}:{shape['id']}:{attribute}",
                "task_id": shape["task_id"],
                "subset_frame": shape["frame"],
                "source_frame": frame["source_frame"],
                "video_id": frame["video_id"],
                "shape_id": shape["id"],
                "track_group": shape.get("group", 0),
                "number_on_sheet": numbers[(shape["task_id"], shape["frame"])][shape["id"]],
                "attribute": attribute,
                "group": group,
                "suggestion": suggestion,
                "decision": "",
                "label_origin": "model_assisted_pending",
                "adjudicated": False,
            })
    for frame in frames:
        if frame["role"] != "detection":
            continue
        if by_frame.get((frame["task_id"], frame["subset_frame"])):
            continue
        items.append({
            "item_id": f"{frame['task_id']}:{frame['subset_frame']}:empty",
            "task_id": frame["task_id"],
            "subset_frame": frame["subset_frame"],
            "source_frame": frame["source_frame"],
            "video_id": frame["video_id"],
            "shape_id": None,
            "track_group": None,
            "number_on_sheet": None,
            "attribute": "empty_frame",
            "group": "empty_frame",
            "suggestion": "",
            "decision": "",
            "label_origin": "model_assisted_pending",
            "adjudicated": False,
        })
    return items


def empty_document(items: list[dict]) -> dict:
    return {
        "schema": SCHEMA,
        "annotator_id": "amedeo",
        "label_origin": "model_assisted_pending",
        "adjudicated": False,
        "exhaustive": False,
        "items": items,
        "exhaustiveness": {},
        "note": "An attribute decision does not confirm that the frame was fully inspected.",
    }


def load_document(path: Path, items: list[dict]) -> dict:
    if not path.exists():
        return empty_document(items)
    document = json.loads(path.read_text())
    previous = {item["item_id"]: item.get("decision", "") for item in document.get("items", [])}
    merged = []
    for item in items:
        copy = dict(item)
        copy["decision"] = previous.get(item["item_id"], "")
        copy["adjudicated"] = False
        copy["label_origin"] = "model_assisted_pending"
        merged.append(copy)
    document["items"] = merged
    document["exhaustiveness"] = document.get("exhaustiveness") or {}
    document["adjudicated"] = False
    document["exhaustive"] = False
    return document


def save_document(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n")


def set_decision(document: dict, item_id: str, value: str) -> None:
    item = _item(document, item_id)
    if item["attribute"] == "empty_frame":
        raise ValueError("an empty frame has no attribute to approve")
    if value == "":
        item["decision"] = ""
        return
    if value not in CHOICES[item["attribute"]]:
        raise ValueError(f"{value} is not valid for {item['attribute']}")
    item["decision"] = value
    item["decision_timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    item["adjudicated"] = False


def approve_group(document: dict, item_ids: list[str], *, confirm: bool) -> int:
    """Write the suggestion onto each listed item. This does not touch exhaustiveness."""

    if confirm is not True:
        raise ValueError("a group approval needs confirm true")
    written = 0
    for item_id in item_ids:
        item = _item(document, item_id)
        if not item["suggestion"]:
            raise ValueError(f"{item_id} has no suggestion to approve")
        set_decision(document, item_id, item["suggestion"])
        written += 1
    return written


def set_exhaustiveness(document: dict, task_id: int, subset_frame: int, source_frame: int, *, confirmed: bool) -> None:
    key = f"{task_id}:{subset_frame}"
    if confirmed is not True:
        document["exhaustiveness"].pop(key, None)
        return
    document["exhaustiveness"][key] = {
        "task_id": task_id,
        "subset_frame": subset_frame,
        "source_frame": source_frame,
        "confirmed": True,
        "confirmation_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "review_status": "annotator_review",
        "adjudicated": False,
        "note": "Explicit full-frame inspection. Attribute approval does not create this record.",
    }


def _item(document: dict, item_id: str) -> dict:
    for item in document["items"]:
        if item["item_id"] == item_id:
            return item
    raise KeyError(item_id)
