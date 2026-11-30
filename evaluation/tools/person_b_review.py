"""Person B's independent pass, then an explicit adjudication step.

The comparison is produced only after Person B's own frames are finished.
A matching pair is listed as an agreement. It stays unadjudicated until
Person B records an approval. This module does not score anything.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from adjudicate_subset import ATTRIBUTES, _box, _match
from metrics import box_iou

ROOT = Path(__file__).resolve().parents[2]
REPORT_PATH = ROOT / "evaluation" / "development_subset_disagreements.json"
RESOLUTION_PATH = ROOT / "evaluation" / "development_subset_person_b_adjudication.json"
ADJUDICATED_PATH = ROOT / "evaluation" / "development_subset_adjudicated.csv"
APPROVALS_PATH = ROOT / "evaluation" / "development_subset_approvals.csv"
CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}
CHOICES = {
    "lane_membership": {"IN_LANE", "OUT_LANE", "UNDETERMINABLE"},
    "occlusion": {"none", "partial", "heavy"},
    "truncation": {"none", "edge"},
    "difficulty": {"normal", "difficult"},
}
DECISIONS = {"accept_a", "accept_b", "redraw"}
GEOMETRY_IOU = 0.80
SCHEMA = "roadvision-subset-person-b-adjudication-1"
OBJECT_FIELDS = (
    "video_id", "source_frame", "frame_index", "role", "split", "kind",
    "class_name", "x1", "y1", "x2", "y2",
    "lane_membership", "occlusion", "truncation", "difficulty", "track_id",
    "label_origin", "annotation_id", "adjudication_id", "decision", "adjudicator_id",
)


def shapes_to_rows(
    shapes: list[dict],
    labels: dict[int, str],
    names: dict[int, str],
    frames: dict[int, dict],
    *,
    label_origin: str | None = None,
) -> list[dict]:
    """Turn one CVAT task into comparison rows. Scores are not copied."""

    rows = []
    for shape in shapes:
        frame = frames[int(shape["frame"])]
        values = {names.get(item["spec_id"], ""): str(item["value"]) for item in shape.get("attributes") or []}
        x1, y1, x2, y2 = (float(value) for value in shape["points"][:4])
        source = str(shape.get("source") or "")
        rows.append({
            "video_id": frame["video_id"],
            "source_frame": int(frame["source_frame"]),
            "subset_frame": int(shape["frame"]),
            "role": frame["role"],
            "split": frame["split"],
            "image": frame["relative_path"],
            "width": int(frame["width"]),
            "height": int(frame["height"]),
            "annotation_id": str(shape["id"]),
            "class_name": labels[int(shape["label_id"])],
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "lane_membership": values.get("lane_membership", ""),
            "occlusion": values.get("occlusion", ""),
            "truncation": values.get("truncation", ""),
            "difficulty": values.get("difficulty", ""),
            "track_id": str(shape.get("group") or 0),
            "label_origin": label_origin or ("manual" if source == "manual" else "model_assisted_pending"),
            "source": source,
        })
    return rows


def compact_report(person_a: list[dict], person_b: list[dict], *, iou_threshold: float = 0.50) -> dict:
    """Return disagreements and unadjudicated agreements.

    Different group numbers are not a disagreement when each identity on one
    side matches exactly one identity on the other. Attribute and class
    differences still are. Nothing in the result is adjudicated.
    """

    pairs = []
    unmatched = []
    frames = {(row["video_id"], int(row["source_frame"]), row.get("role", "")) for row in person_a + person_b}
    for video_id, source_frame, role in sorted(frames):
        left = [row for row in person_a if _same_frame(row, video_id, source_frame, role)]
        right = [row for row in person_b if _same_frame(row, video_id, source_frame, role)]
        matched, used_left, used_right = _match(left, right, iou_threshold)
        for left_index, right_index in matched:
            pairs.append((left[left_index], right[right_index]))
        for index, row in enumerate(left):
            if index not in used_left:
                unmatched.append(_case("missing_in_b", row, None, ["object"]))
        for index, row in enumerate(right):
            if index not in used_right:
                unmatched.append(_case("extra_in_b", None, row, ["object"]))
    consistent = _consistent_identities(pairs)
    disagreements = list(unmatched)
    agreements = []
    for one, two in pairs:
        reasons = []
        if one.get("class_name") != two.get("class_name"):
            reasons.append("class")
        if box_iou(_box(one), _box(two)) < GEOMETRY_IOU:
            reasons.append("geometry")
        for name in ATTRIBUTES:
            if one.get(name) != two.get(name):
                reasons.append(name)
        identity = (one.get("video_id"), one.get("role", ""), str(one.get("track_id", "")), str(two.get("track_id", "")))
        if str(one.get("track_id", "")) != str(two.get("track_id", "")) and identity not in consistent:
            reasons.append("track_id")
        item = _case("matched_difference" if reasons else "agreement", one, two, reasons)
        if reasons:
            disagreements.append(item)
        else:
            agreements.append(item)
    return {
        "schema": "roadvision-subset-disagreement-report-1",
        "adjudicated": False,
        "disagreements": disagreements,
        "agreements": agreements,
        "note": "An agreement is not adjudication. Person B has to approve it.",
    }


def empty_resolution(report: dict, *, forbidden_ids: tuple[str, ...] = ()) -> dict:
    items = []
    for item in report.get("disagreements", []):
        copy = dict(item)
        copy["decision"] = ""
        copy["redraw"] = None
        copy["adjudicated"] = False
        items.append(copy)
    return {
        "schema": SCHEMA,
        "adjudicator_id": "",
        "forbidden_ids": [item for item in forbidden_ids if item],
        "adjudicated": False,
        "agreements_approved": False,
        "items": items,
        "agreements": report.get("agreements", []),
        "note": "Agreements stay unadjudicated until the approval below is recorded.",
    }


def set_adjudicator(document: dict, adjudicator_id: str) -> None:
    identity = adjudicator_id.strip()
    if not identity:
        raise ValueError("the reviewer id is empty")
    forbidden = {item.casefold() for item in document.get("forbidden_ids", [])}
    if identity.casefold() in forbidden:
        raise ValueError("Person B has to be a different reviewer from Person A")
    document["adjudicator_id"] = identity
    document["adjudicated"] = False


def set_resolution(document: dict, item_id: str, decision: str, redraw: dict | None = None) -> None:
    if not document.get("adjudicator_id"):
        raise ValueError("enter the reviewer id before deciding")
    if decision not in DECISIONS:
        raise ValueError(f"{decision} is not a decision")
    item = _resolution_item(document, item_id)
    if decision == "redraw":
        item["redraw"] = _checked_redraw(redraw or {}, item.get("role", ""))
    else:
        item["redraw"] = None
    item["decision"] = decision
    item["adjudicator_id"] = document["adjudicator_id"]
    item["decision_timestamp"] = _stamp()
    item["adjudicated"] = False
    document["adjudicated"] = False


def approve_agreements(document: dict, *, confirm: bool, adjudicator_id: str) -> None:
    """Record one explicit approval for every agreeing object. Nothing is scored."""

    if confirm is not True:
        raise ValueError("agreement approval needs confirm true")
    set_adjudicator(document, adjudicator_id)
    document["agreements_approved"] = True
    document["agreements_approved_at"] = _stamp()
    document["adjudicated"] = False


def finalize_tables(document: dict, manifest: list[dict]) -> tuple[list[dict], list[dict]]:
    """Build the approval tables. Raises while any required approval is missing."""

    if document.get("agreements_approved") is not True:
        raise ValueError("the agreeing objects have not been approved")
    identity = document.get("adjudicator_id", "").strip()
    if not identity:
        raise ValueError("the reviewer id is empty")
    objects = []
    for item in document["items"]:
        if item.get("decision") not in DECISIONS:
            raise ValueError(f"{item['item_id']} has no decision")
        chosen = _chosen_object(item)
        if chosen is None:
            continue
        objects.append(_adjudicated_row(chosen, item, identity))
    if document["agreements_approved"]:
        for item in document["agreements"]:
            objects.append(_adjudicated_row(item["person_a"], item, identity))
    required = {(row["video_id"], int(row["source_frame"])) for row in manifest}
    approvals = []
    for video_id, frame in sorted(required):
        source = next(row for row in manifest if row["video_id"] == video_id and int(row["source_frame"]) == frame)
        approvals.append({
            "video_id": video_id,
            "frame_index": str(frame),
            "exhaustive": "true",
            "approved": "true",
            "adjudicator_id": identity,
            "split": source.get("split", ""),
        })
    return objects, approvals


def _same_frame(row: dict, video_id: str, source_frame: int, role: str) -> bool:
    return row["video_id"] == video_id and int(row["source_frame"]) == source_frame and row.get("role", "") == role


def _consistent_identities(pairs: list[tuple[dict, dict]]) -> set[tuple]:
    grouped: dict[tuple, list[tuple[str, str]]] = {}
    for one, two in pairs:
        key = (one.get("video_id"), one.get("role", ""))
        grouped.setdefault(key, []).append((str(one.get("track_id", "")), str(two.get("track_id", ""))))
    consistent = set()
    for key, links in grouped.items():
        forward: dict[str, set[str]] = {}
        backward: dict[str, set[str]] = {}
        for left_id, right_id in links:
            forward.setdefault(left_id, set()).add(right_id)
            backward.setdefault(right_id, set()).add(left_id)
        for left_id, right_id in links:
            if len(forward[left_id]) == 1 and len(backward[right_id]) == 1:
                consistent.add((key[0], key[1], left_id, right_id))
    return consistent


def _case(kind: str, person_a: dict | None, person_b: dict | None, reasons: list[str]) -> dict:
    source = person_a or person_b or {}
    item_id = ":".join((
        str(source.get("video_id", "")),
        str(source.get("source_frame", "")),
        kind,
        str((person_a or {}).get("annotation_id", "")),
        str((person_b or {}).get("annotation_id", "")),
    ))
    return {
        "item_id": item_id,
        "video_id": source.get("video_id", ""),
        "source_frame": int(source.get("source_frame", 0)),
        "subset_frame": source.get("subset_frame"),
        "role": source.get("role", ""),
        "split": source.get("split", ""),
        "image": source.get("image", ""),
        "width": source.get("width"),
        "height": source.get("height"),
        "kind": kind,
        "reasons": reasons,
        "person_a": person_a,
        "person_b": person_b,
        "adjudicated": False,
    }


def _resolution_item(document: dict, item_id: str) -> dict:
    for item in document["items"]:
        if item["item_id"] == item_id:
            return item
    raise KeyError(item_id)


def _checked_redraw(redraw: dict, role: str) -> dict:
    if redraw.get("class_name") not in CLASSES:
        raise ValueError("redraw needs a class")
    box = [float(redraw[name]) for name in ("x1", "y1", "x2", "y2")]
    if not (box[2] > box[0] and box[3] > box[1]):
        raise ValueError("redraw box is empty")
    checked = {"class_name": redraw["class_name"]}
    for name, choices in CHOICES.items():
        if redraw.get(name) not in choices:
            raise ValueError(f"redraw {name} is missing")
        checked[name] = redraw[name]
    track_id = str(redraw.get("track_id", "")).strip()
    if role == "tracking" and not track_id:
        raise ValueError("a tracking redraw needs a track id")
    checked.update({"x1": box[0], "y1": box[1], "x2": box[2], "y2": box[3], "track_id": track_id or "0"})
    return checked


def _chosen_object(item: dict) -> dict | None:
    decision = item["decision"]
    if decision == "redraw":
        base = item.get("person_a") or item.get("person_b") or {}
        chosen = dict(base)
        chosen.update(item["redraw"])
        return chosen
    if decision == "accept_a":
        return item.get("person_a")
    if decision == "accept_b":
        return item.get("person_b")
    raise ValueError(item["item_id"])


def _adjudicated_row(chosen: dict, item: dict, adjudicator_id: str) -> dict:
    frame = int(chosen["source_frame"])
    adjudication_id = f"{adjudicator_id}:{item['item_id']}"
    return {
        "video_id": chosen["video_id"],
        "source_frame": frame,
        "frame_index": str(frame),
        "role": chosen.get("role", item.get("role", "")),
        "split": chosen.get("split", item.get("split", "")),
        "kind": "object",
        "class_name": chosen["class_name"],
        "x1": chosen["x1"], "y1": chosen["y1"], "x2": chosen["x2"], "y2": chosen["y2"],
        "lane_membership": chosen["lane_membership"],
        "occlusion": chosen["occlusion"],
        "truncation": chosen["truncation"],
        "difficulty": chosen["difficulty"],
        "track_id": str(chosen.get("track_id", "")),
        "label_origin": "adjudicated",
        "annotation_id": adjudication_id,
        "adjudication_id": adjudication_id,
        "decision": item.get("decision") or "accept_a",
        "adjudicator_id": adjudicator_id,
    }


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def comparison_summary(report: dict) -> dict:
    """Count disagreement kinds. An agreement is not a verification."""

    from collections import Counter

    kinds = Counter(item["kind"] for item in report["disagreements"])
    reasons = Counter(reason for item in report["disagreements"] for reason in item["reasons"])
    only_a = sorted({(item["role"], item["video_id"], item["source_frame"]) for item in report["disagreements"] if item["kind"] == "missing_in_b"})
    only_b = sorted({(item["role"], item["video_id"], item["source_frame"]) for item in report["disagreements"] if item["kind"] == "extra_in_b"})
    return {
        "banner": "AUTOMATED COMPARISON — AGREEMENT IS NOT INDEPENDENT VERIFICATION",
        "adjudicated": False,
        "agreements": len(report["agreements"]),
        "disagreements": len(report["disagreements"]),
        "missing_in_second_pass": kinds["missing_in_b"],
        "extra_in_second_pass": kinds["extra_in_b"],
        "class": reasons["class"],
        "geometry": reasons["geometry"],
        "lane_membership": reasons["lane_membership"],
        "occlusion": reasons["occlusion"],
        "truncation": reasons["truncation"],
        "difficulty": reasons["difficulty"],
        "track_id": reasons["track_id"],
        "frames_with_objects_only_in_person_a": [list(item) for item in only_a],
        "frames_with_objects_only_in_second_pass": [list(item) for item in only_b],
    }


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def save_json(path: Path, document: dict) -> None:
    path.write_text(json.dumps(document, indent=2) + "\n")
