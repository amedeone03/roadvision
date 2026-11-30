"""Review decisions for local CVAT task det-rv-seq-05, frames 5–59.

Choices stay in a gitignored file. Accepting a proposal records a
model-assisted reviewer choice. It does not adjudicate the box and it does
not change CVAT unless sync is started with --apply.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REVIEW_DIR = (
    ROOT
    / "data/evaluation/prepared/rv-seq-05/detection_drafts/review_frames_5_59"
)
BACKUP_DIR = ROOT / "data/evaluation/prepared/rv-seq-05/detection_drafts/backups"
FRAME_MAP = ROOT / "evaluation/annotation_task_frames.csv"
DECISIONS_PATH = REVIEW_DIR / "human_decisions.json"
DECISIONS_CSV = REVIEW_DIR / "human_decisions.csv"

TASK_NAME = "det-rv-seq-05"
TASK_ID = 1
JOB_ID = 1
FRAME_LO = 5
FRAME_HI = 59
EXPECTED_SHAPES = 484
UNSET = "__undefined__"
LABEL_ORIGIN = "model_assisted_pending"
SCHEMA = "roadvision-review-decisions-1"

LANES = ("IN_LANE", "OUT_LANE", "UNDETERMINABLE")
OCCLUSIONS = ("none", "partial", "heavy")
TRUNCATIONS = ("none", "edge")
DIFFICULTIES = ("normal", "difficult")
ATTRIBUTES = ("lane_membership", "occlusion", "truncation", "difficulty")
CHOICES = {
    "lane_membership": LANES,
    "occlusion": OCCLUSIONS,
    "truncation": TRUNCATIONS,
    "difficulty": DIFFICULTIES,
}
MISS_DECISIONS = ("add", "reject", "needs_review")
SPEC_NAMES = {
    9: "lane_membership",
    10: "occlusion",
    11: "truncation",
    12: "difficulty",
    21: "lane_membership",
    22: "occlusion",
    23: "truncation",
    24: "difficulty",
}
SHAPE_KEYS = (
    "id", "label_id", "type", "frame", "group", "source", "score",
    "occluded", "outside", "z_order", "rotation", "points", "attributes",
)


def empty_document() -> dict:
    return {
        "schema": SCHEMA,
        "task_name": TASK_NAME,
        "cvat_task_id": TASK_ID,
        "cvat_job_id": JOB_ID,
        "split": "train",
        "label_origin": LABEL_ORIGIN,
        "adjudicated": False,
        "note": (
            "Approving a value queues a model-assisted choice for an explicit "
            "CVAT batch. It is not independent adjudication and it does not "
            "change the annotation until that batch is applied."
        ),
        "shapes": {},
        "misses": {},
        "exhaustiveness": {},
    }


# The two frame-5 cars already checked against the source image. Their
# decision stays "add"; these notes only record that check. They are not in CVAT.
CONFIRMED_ADDITIONS = {
    "5:659.4,363.2,678.1,381.0": {
        "box_verified": True,
        "geometry_needs_correction": False,
        "attributes": {
            "lane_membership": "UNDETERMINABLE",
            "occlusion": "none",
            "truncation": "none",
            "difficulty": "difficult",
        },
    },
    "5:235.6,373.7,278.4,401.4": {
        "box_verified": True,
        "geometry_needs_correction": False,
        "attributes": {
            "lane_membership": "OUT_LANE",
            "occlusion": "none",
            "truncation": "none",
            "difficulty": "difficult",
        },
    },
}


def load_document(path: Path) -> dict:
    if not path.exists():
        return empty_document()
    document = json.loads(path.read_text())
    if document.get("schema") != SCHEMA:
        raise ValueError(f"unexpected decisions schema in {path}")
    document["adjudicated"] = False
    document["label_origin"] = LABEL_ORIGIN
    document.setdefault("shapes", {})
    document.setdefault("misses", {})
    document.setdefault("exhaustiveness", {})
    for record in document["misses"].values():
        _normalize_miss(record)
    return document


def _normalize_miss(record: dict) -> None:
    confirmed = CONFIRMED_ADDITIONS.get(record.get("miss_id"))
    if confirmed and "box_verified" not in record and record.get("decision") == "add":
        record["box_verified"] = confirmed["box_verified"]
        record["geometry_needs_correction"] = confirmed["geometry_needs_correction"]
        record["attributes"] = dict(confirmed["attributes"])
    record.setdefault("box_verified", False)
    record.setdefault("geometry_needs_correction", False)
    record.setdefault("attributes", {})
    record["added_to_cvat"] = bool(record.get("added_to_cvat"))
    record["adjudicated"] = False
    record["label_origin"] = LABEL_ORIGIN


def attributes_complete(values: dict | None) -> bool:
    values = values or {}
    return all(values.get(name) in CHOICES[name] for name in ATTRIBUTES)


def _write_csv(path: Path, document: dict) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "record_type", "cvat_shape_id", "miss_id", "cvat_frame",
                "source_frame", "file_name", "class_name", "model_source",
                "label_origin", "adjudicated", "attribute", "proposal",
                "selected_value", "review_status", "x1", "y1", "x2", "y2",
                "box_verified", "geometry_needs_correction", "attributes_complete",
                "added_to_cvat", "confirmation_timestamp",
            ),
        )
        writer.writeheader()
        for entry in document["shapes"].values():
            for attribute, field in entry["fields"].items():
                writer.writerow({
                    "record_type": "shape",
                    "cvat_shape_id": entry["cvat_shape_id"],
                    "miss_id": "",
                    "cvat_frame": entry["cvat_frame"],
                    "source_frame": entry["source_frame"],
                    "file_name": entry["file_name"],
                    "class_name": entry["class_name"],
                    "model_source": entry["model_source"],
                    "label_origin": LABEL_ORIGIN,
                    "adjudicated": False,
                    "attribute": attribute,
                    "proposal": field.get("proposal") or "",
                    "selected_value": field.get("value") or "",
                    "review_status": field.get("status") or "",
                    "x1": entry["points"][0],
                    "y1": entry["points"][1],
                    "x2": entry["points"][2],
                    "y2": entry["points"][3],
                })
        for miss_id, miss in document["misses"].items():
            writer.writerow({
                "record_type": "miss",
                "cvat_shape_id": "",
                "miss_id": miss_id,
                "cvat_frame": miss["cvat_frame"],
                "source_frame": miss["source_frame"],
                "file_name": miss["file_name"],
                "class_name": miss["class_name"],
                "model_source": "",
                "label_origin": LABEL_ORIGIN,
                "adjudicated": False,
                "attribute": "",
                "proposal": "",
                "selected_value": "",
                "review_status": miss["decision"],
                "x1": miss["points"][0],
                "y1": miss["points"][1],
                "x2": miss["points"][2],
                "y2": miss["points"][3],
                "box_verified": bool(miss.get("box_verified")),
                "geometry_needs_correction": bool(miss.get("geometry_needs_correction")),
                "attributes_complete": attributes_complete(miss.get("attributes")),
                "added_to_cvat": bool(miss.get("added_to_cvat")),
                "confirmation_timestamp": "",
            })
        for record in document.get("exhaustiveness", {}).values():
            writer.writerow({
                "record_type": "exhaustiveness",
                "cvat_shape_id": "",
                "miss_id": "",
                "cvat_frame": record["cvat_frame"],
                "source_frame": record["source_frame"],
                "file_name": record["file_name"],
                "class_name": "",
                "model_source": "",
                "label_origin": LABEL_ORIGIN,
                "adjudicated": False,
                "attribute": "",
                "proposal": "",
                "selected_value": "",
                "review_status": record["review_status"],
                "x1": "",
                "y1": "",
                "x2": "",
                "y2": "",
                "box_verified": "",
                "geometry_needs_correction": "",
                "attributes_complete": "",
                "added_to_cvat": "",
                "confirmation_timestamp": record["confirmation_timestamp"],
            })


def save_document(path: Path, document: dict) -> None:
    document["adjudicated"] = False
    document["label_origin"] = LABEL_ORIGIN
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n")
    _write_csv(path.with_suffix(".csv"), document)


def attribute_map(shape: dict) -> dict[str, str]:
    found = {}
    for item in shape.get("attributes") or []:
        name = SPEC_NAMES.get(int(item["spec_id"]))
        if name:
            found[name] = str(item["value"])
    for name in ATTRIBUTES:
        found.setdefault(name, UNSET)
    return found


def fingerprint(shape: dict) -> dict:
    return {
        "points": [round(float(value), 2) for value in shape["points"]],
        "label_id": int(shape["label_id"]),
        "frame": int(shape["frame"]),
        "source": shape["source"],
        "occluded": bool(shape["occluded"]),
        "attributes": attribute_map(shape),
    }


def load_frame_map(path: Path = FRAME_MAP) -> dict[int, dict]:
    frames = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["task_id"] != TASK_NAME or row["role"] != "detection":
                continue
            frames[int(row["cvat_frame"])] = {
                "source_frame": int(row["source_frame"]),
                "file_name": Path(row["relative_path"]).name,
                "relative_path": row["relative_path"],
                "width": int(row["width"]),
                "height": int(row["height"]),
            }
    return frames


def miss_id(row: dict) -> str:
    coords = ",".join(f"{float(row[key]):.1f}" for key in ("x1", "y1", "x2", "y2"))
    return f"{int(row['cvat_frame'])}:{coords}"


def _flags(meta: dict, lane: dict, current: dict[str, str]) -> list[str]:
    flags = [f"missing:{name}" for name in ATTRIBUTES if current[name] == UNSET]
    if meta.get("occlusion_batch") == "occlusion_review":
        flags.append("possible_occlusion")
    if meta.get("proposed_truncation") == "edge" or meta.get("truncation_batch") == "truncation_review":
        flags.append("border")
    if meta.get("review_flags"):
        flags.append("suspicious")
        flags.extend(part for part in meta["review_flags"].split("|") if part)
    if lane.get("proposed_lane_membership") == "UNDETERMINABLE":
        flags.append("lane_uncertain")
    elif lane.get("proposed_lane_membership") == "OUT_LANE":
        flags.append("lane_out_proposal")
    return flags


def build_catalog(annotations: dict, review_dir: Path, frame_map: dict[int, dict]) -> dict:
    meta = {int(row["shape_id"]): row for row in csv.DictReader((review_dir / "metadata_batch.csv").open())}
    lane = {int(row["shape_id"]): row for row in csv.DictReader((review_dir / "lane_review.csv").open())}
    misses = []
    for row in csv.DictReader((review_dir / "possible_misses.csv").open()):
        mapped = frame_map[int(row["cvat_frame"])]
        misses.append({
            "miss_id": miss_id(row),
            "cvat_frame": int(row["cvat_frame"]),
            "source_frame": int(row["source_frame"]),
            "file_name": row["file_name"],
            "class_name": row["class_name"],
            "shorter_side": float(row["shorter_side"]),
            "detector_score": float(row["detector_score"]),
            "reasons": row["reasons"],
            "best_overlap": float(row["best_overlap"]),
            "points": [float(row[key]) for key in ("x1", "y1", "x2", "y2")],
            "relative_path": mapped["relative_path"],
        })
    shapes = []
    for shape in annotations["shapes"]:
        frame = int(shape["frame"])
        if frame < FRAME_LO or frame > FRAME_HI:
            continue
        shape_id = int(shape["id"])
        current = attribute_map(shape)
        meta_row = meta[shape_id]
        lane_row = lane[shape_id]
        mapped = frame_map[frame]
        shapes.append({
            "shape_id": shape_id,
            "cvat_frame": frame,
            "source_frame": int(meta_row["source_frame"]),
            "file_name": meta_row["file_name"],
            "relative_path": mapped["relative_path"],
            "class_name": meta_row["class_name"],
            "label_id": int(shape["label_id"]),
            "model_source": shape["source"],
            "score": shape.get("score"),
            "occluded": bool(shape["occluded"]),
            "points": [float(value) for value in shape["points"]],
            "current": current,
            "proposed": {
                "lane_membership": lane_row["proposed_lane_membership"],
                "occlusion": meta_row["proposed_occlusion"],
                "truncation": meta_row["proposed_truncation"],
                "difficulty": meta_row["proposed_difficulty"],
            },
            "proposal_notes": {
                "lane_membership": lane_row["evidence"],
                "lane_uncertainty": lane_row["uncertainty"],
                "occlusion": meta_row["occlusion_reason"],
                "truncation": meta_row["truncation_reason"],
                "difficulty": meta_row["difficulty_reason"],
            },
            "flags": _flags(meta_row, lane_row, current),
            "seen": fingerprint(shape),
        })
    if len(shapes) != 433:
        raise ValueError(f"expected 433 shapes on frames 5–59, found {len(shapes)}")
    return {
        "task_name": TASK_NAME,
        "width": 1164,
        "height": 874,
        "shapes": shapes,
        "misses": misses,
        "shape_count": len(annotations["shapes"]),
    }


def _approved_value(fields: dict, name: str) -> str:
    field = fields.get(name) or {}
    if field.get("status") == "approved" and field.get("value"):
        return str(field["value"])
    return ""


def open_attributes(shape: dict, fields: dict) -> list[str]:
    open_names = []
    for name in ATTRIBUTES:
        if _approved_value(fields, name):
            continue
        if shape["current"].get(name) in (None, "", UNSET):
            open_names.append(name)
    return open_names


def frame_status(catalog: dict, document: dict, frame: int) -> dict:
    shapes = [shape for shape in catalog["shapes"] if shape["cvat_frame"] == frame]
    misses = [miss for miss in catalog["misses"] if miss["cvat_frame"] == frame]
    complete = 0
    missing_ids = []
    for shape in shapes:
        fields = document.get("shapes", {}).get(str(shape["shape_id"]), {}).get("fields", {})
        if open_attributes(shape, fields):
            missing_ids.append(shape["shape_id"])
        else:
            complete += 1
    awaiting = 0
    unresolved = 0
    for miss in misses:
        saved = document.get("misses", {}).get(miss["miss_id"])
        decision = None if saved is None else saved.get("decision")
        if decision in (None, "", "needs_review"):
            unresolved += 1
        elif decision == "add" and not saved.get("added_to_cvat"):
            awaiting += 1
    scan = document.get("exhaustiveness", {}).get(str(frame), {})
    exhaustive = bool(scan.get("confirmed"))
    done = bool(shapes) and complete == len(shapes) and awaiting == 0 and unresolved == 0 and exhaustive
    sample = shapes[0] if shapes else (misses[0] if misses else None)
    return {
        "cvat_frame": frame,
        "source_frame": None if sample is None else sample["source_frame"],
        "file_name": None if sample is None else sample["file_name"],
        "boxes": len(shapes),
        "complete_boxes": complete,
        "missing_boxes": len(missing_ids),
        "missing_shape_ids": missing_ids,
        "adds_awaiting_insertion": awaiting,
        "unresolved_misses": unresolved,
        "exhaustive_scan": exhaustive,
        "complete": done,
    }


def frame_view(catalog: dict, document: dict, frame: int) -> dict:
    if frame < FRAME_LO or frame > FRAME_HI:
        raise ValueError("frame is outside 5–59")
    shapes = []
    for shape in catalog["shapes"]:
        if shape["cvat_frame"] != frame:
            continue
        saved = document["shapes"].get(str(shape["shape_id"]), {})
        fields = saved.get("fields", {})
        shapes.append({
            **shape,
            "decision": fields,
            "open_attributes": open_attributes(shape, fields),
            "decision_stale": bool(saved) and saved.get("seen") != shape["seen"],
        })
    misses = []
    for miss in catalog["misses"]:
        if miss["cvat_frame"] != frame:
            continue
        saved = document["misses"].get(miss["miss_id"])
        misses.append({
            **miss,
            "decision": None if saved is None else saved.get("decision"),
            "review_state": "not_reviewed" if saved is None else saved.get("decision"),
            "box_verified": bool(saved and saved.get("box_verified")),
            "geometry_needs_correction": bool(saved and saved.get("geometry_needs_correction")),
            "attributes": {} if saved is None else dict(saved.get("attributes") or {}),
            "attributes_complete": attributes_complete(None if saved is None else saved.get("attributes")),
            "added_to_cvat": bool(saved and saved.get("added_to_cvat")),
        })
    sample = shapes[0] if shapes else misses[0]
    return {
        "cvat_frame": frame,
        "source_frame": sample["source_frame"],
        "file_name": sample["file_name"],
        "relative_path": sample["relative_path"],
        "width": catalog["width"],
        "height": catalog["height"],
        "shapes": shapes,
        "misses": misses,
        "label_origin": LABEL_ORIGIN,
        "adjudicated": False,
        "status": frame_status(catalog, document, frame),
        "exhaustiveness": document.get("exhaustiveness", {}).get(str(frame)),
    }


def _shape_entry(document: dict, shape: dict) -> dict:
    entry = document["shapes"].get(str(shape["shape_id"]))
    if entry is None:
        entry = {
            "cvat_shape_id": shape["shape_id"],
            "cvat_frame": shape["cvat_frame"],
            "source_frame": shape["source_frame"],
            "file_name": shape["file_name"],
            "class_name": shape["class_name"],
            "label_id": shape["label_id"],
            "model_source": shape["model_source"],
            "label_origin": LABEL_ORIGIN,
            "adjudicated": False,
            "points": shape["seen"]["points"],
            "seen": shape["seen"],
            "fields": {},
        }
        document["shapes"][str(shape["shape_id"])] = entry
    elif entry["seen"] != shape["seen"]:
        raise ValueError("CVAT attributes changed since this decision; reload and choose again")
    entry["adjudicated"] = False
    entry["label_origin"] = LABEL_ORIGIN
    return entry


def set_attribute(document: dict, catalog: dict, shape_id: int, attribute: str, value: str, status: str) -> None:
    if attribute not in CHOICES:
        raise ValueError(f"unknown attribute {attribute}")
    if status not in {"approved", "rejected", "clear"}:
        raise ValueError(f"unknown status {status}")
    shape = next((item for item in catalog["shapes"] if item["shape_id"] == shape_id), None)
    if shape is None:
        raise ValueError(f"shape {shape_id} is not in frames 5–59")
    if status == "clear":
        entry = document["shapes"].get(str(shape_id))
        if entry:
            entry["fields"].pop(attribute, None)
            if not entry["fields"]:
                document["shapes"].pop(str(shape_id), None)
        return
    if status == "approved" and value not in CHOICES[attribute]:
        raise ValueError(f"{value!r} is not a {attribute} choice")
    if status == "rejected":
        value = ""
    entry = _shape_entry(document, shape)
    entry["fields"][attribute] = {
        "proposal": shape["proposed"].get(attribute) or "",
        "value": value,
        "status": status,
    }


def set_miss(
    document: dict,
    catalog: dict,
    miss_key: str,
    decision: str | None = None,
    *,
    box_verified: bool | None = None,
    geometry_needs_correction: bool | None = None,
) -> None:
    if decision not in MISS_DECISIONS and decision not in {None, "clear"}:
        raise ValueError(f"unknown miss decision {decision}")
    miss = next((item for item in catalog["misses"] if item["miss_id"] == miss_key), None)
    if miss is None:
        raise ValueError(f"unknown withheld proposal {miss_key}")
    previous = document["misses"].get(miss_key)
    if decision == "clear":
        document["misses"].pop(miss_key, None)
        return
    if decision is None:
        if previous is None:
            raise ValueError("choose add, reject, or needs further review first")
        decision = previous["decision"]
    record = {
        "miss_id": miss_key,
        "cvat_frame": miss["cvat_frame"],
        "source_frame": miss["source_frame"],
        "file_name": miss["file_name"],
        "class_name": miss["class_name"],
        "points": list(miss["points"]),
        "decision": decision,
        "label_origin": LABEL_ORIGIN,
        "adjudicated": False,
        "box_verified": bool(previous.get("box_verified")) if box_verified is None and previous else False,
        "geometry_needs_correction": (
            bool(previous.get("geometry_needs_correction"))
            if geometry_needs_correction is None and previous else False
        ),
        "attributes": dict(previous.get("attributes") or {}) if previous else {},
        "added_to_cvat": bool(previous.get("added_to_cvat")) if previous else False,
    }
    if box_verified is not None:
        record["box_verified"] = bool(box_verified)
    if geometry_needs_correction is not None:
        record["geometry_needs_correction"] = bool(geometry_needs_correction)
    document["misses"][miss_key] = record


def set_miss_attribute(document: dict, catalog: dict, miss_key: str, attribute: str, value: str) -> None:
    if attribute not in CHOICES:
        raise ValueError(f"unknown attribute {attribute}")
    if value not in CHOICES[attribute]:
        raise ValueError(f"{value!r} is not a {attribute} choice")
    record = document["misses"].get(miss_key)
    if record is None or record.get("decision") != "add":
        raise ValueError("attributes can be recorded only for an accepted proposal")
    if not any(miss["miss_id"] == miss_key for miss in catalog["misses"]):
        raise ValueError(f"unknown withheld proposal {miss_key}")
    record.setdefault("attributes", {})[attribute] = value
    record["added_to_cvat"] = bool(record.get("added_to_cvat"))
    record["adjudicated"] = False
    record["label_origin"] = LABEL_ORIGIN


def approve_frame_proposals(document: dict, catalog: dict, frame: int, attributes: list[str], confirm: bool) -> int:
    if confirm is not True:
        raise ValueError("explicit confirmation is required")
    if frame < FRAME_LO or frame > FRAME_HI:
        raise ValueError("frame is outside 5–59")
    unknown = [name for name in attributes if name not in ATTRIBUTES]
    if unknown:
        raise ValueError(f"unknown attribute {unknown[0]}")
    written = 0
    for shape in catalog["shapes"]:
        if shape["cvat_frame"] != frame:
            continue
        for name in attributes:
            proposal = shape["proposed"].get(name) or ""
            if proposal not in CHOICES[name]:
                continue
            set_attribute(document, catalog, shape["shape_id"], name, proposal, "approved")
            written += 1
    return written


def set_exhaustiveness(document: dict, catalog: dict, frame: int, confirmed: bool, timestamp: str) -> None:
    if confirmed not in (True, False):
        raise ValueError("confirmation must be explicit")
    if frame < FRAME_LO or frame > FRAME_HI:
        raise ValueError("frame is outside 5–59")
    document.setdefault("exhaustiveness", {})
    if not confirmed:
        document["exhaustiveness"].pop(str(frame), None)
        return
    if not timestamp:
        raise ValueError("a confirmation timestamp is required")
    sample = next((shape for shape in catalog["shapes"] if shape["cvat_frame"] == frame), None)
    if sample is None:
        sample = next((miss for miss in catalog["misses"] if miss["cvat_frame"] == frame), None)
    if sample is None:
        raise ValueError("frame has no review objects")
    document["exhaustiveness"][str(frame)] = {
        "cvat_frame": frame,
        "source_frame": sample["source_frame"],
        "file_name": sample["file_name"],
        "confirmed": True,
        "confirmation_timestamp": timestamp,
        "review_status": "annotator_review",
        "label_origin": LABEL_ORIGIN,
        "adjudicated": False,
    }


def _checkbox(occlusion: str | None, live_occluded: bool) -> bool:
    if occlusion is None:
        return bool(live_occluded)
    if occlusion == "none":
        return False
    return True


def build_plan(catalog: dict, document: dict, live_shapes: list[dict]) -> dict:
    live = {int(shape["id"]): shape for shape in live_shapes}
    catalog_by_id = {shape["shape_id"]: shape for shape in catalog["shapes"]}
    updates = []
    skipped = []
    unchanged = []
    field_count = 0
    for shape_id_text, entry in document["shapes"].items():
        shape_id = int(shape_id_text)
        approved = {
            name: field["value"]
            for name, field in entry.get("fields", {}).items()
            if field.get("status") == "approved" and field.get("value")
        }
        if not approved:
            continue
        catalog_shape = catalog_by_id.get(shape_id)
        live_shape = live.get(shape_id)
        if catalog_shape is None or live_shape is None:
            skipped.append({"shape_id": shape_id, "reason": "shape is not in the train review set"})
            continue
        if int(live_shape["frame"]) < FRAME_LO or int(live_shape["frame"]) > FRAME_HI:
            skipped.append({"shape_id": shape_id, "reason": "frame is outside 5–59"})
            continue
        if fingerprint(live_shape) != entry.get("seen"):
            skipped.append({"shape_id": shape_id, "reason": "CVAT changed since the decision"})
            continue
        if live_shape["source"] == "manual":
            skipped.append({"shape_id": shape_id, "reason": "source is manual"})
            continue
        edited = {key: live_shape[key] for key in SHAPE_KEYS}
        edited["points"] = [float(value) for value in live_shape["points"]]
        edited["source"] = live_shape["source"]
        current = attribute_map(live_shape)
        proposed_values = dict(current)
        proposed_values.update(approved)
        edited["attributes"] = []
        for item in live_shape["attributes"]:
            name = SPEC_NAMES.get(int(item["spec_id"]))
            value = proposed_values[name] if name in proposed_values else str(item["value"])
            edited["attributes"].append({"spec_id": int(item["spec_id"]), "value": value})
        edited["occluded"] = _checkbox(approved.get("occlusion"), bool(live_shape["occluded"]))
        same_attrs = attribute_map(edited) == current and edited["occluded"] is bool(live_shape["occluded"])
        if same_attrs:
            unchanged.append(shape_id)
            continue
        updates.append(edited)
        field_count += sum(1 for name, value in approved.items() if current.get(name) != value)
        if edited["occluded"] is not bool(live_shape["occluded"]):
            field_count += 1
    held = [
        miss for miss in document["misses"].values()
        if miss.get("decision") == "add"
    ]
    return {
        "updates": updates,
        "skipped": skipped,
        "unchanged": unchanged,
        "held_additions": held,
        "field_count": field_count,
    }


def verify_applied(before: dict, after: dict, updates: list[dict]) -> list[str]:
    before_by_id = {int(shape["id"]): shape for shape in before["shapes"]}
    after_by_id = {int(shape["id"]): shape for shape in after["shapes"]}
    problems = []
    if set(before_by_id) != set(after_by_id) or len(after["shapes"]) != len(before["shapes"]):
        problems.append("shape set changed")
        return problems
    updated = {int(shape["id"]): shape for shape in updates}
    for shape_id, previous in before_by_id.items():
        current = after_by_id[shape_id]
        for key in ("points", "label_id", "frame", "source", "score"):
            if current.get(key) != previous.get(key):
                problems.append(f"{shape_id} {key}")
        if current.get("source") == "manual" and previous.get("source") != "manual":
            problems.append(f"{shape_id} promoted to manual")
        if shape_id not in updated:
            if current.get("attributes") != previous.get("attributes") or current.get("occluded") != previous.get("occluded"):
                problems.append(f"{shape_id} changed")
            continue
        expected = attribute_map(updated[shape_id])
        if attribute_map(current) != expected:
            problems.append(f"{shape_id} attributes")
        if bool(current.get("occluded")) is not bool(updated[shape_id]["occluded"]):
            problems.append(f"{shape_id} occluded checkbox")
        occlusion = expected["occlusion"]
        if occlusion == "none" and current.get("occluded") is True:
            problems.append(f"{shape_id} occlusion conflict")
        if occlusion in {"partial", "heavy"} and current.get("occluded") is not True:
            problems.append(f"{shape_id} occlusion checkbox off")
        if int(current["frame"]) < FRAME_LO:
            problems.append(f"{shape_id} is on frame {current['frame']}")
    return problems


def apply_approved(
    client,
    catalog: dict,
    document: dict,
    backup_dir: Path,
    stamp: str,
    *,
    expected_shapes: int = EXPECTED_SHAPES,
) -> dict:
    status, before = client.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200:
        raise RuntimeError(f"annotations HTTP {status}")
    if len(before["shapes"]) != expected_shapes:
        raise RuntimeError(f"expected {expected_shapes} shapes, found {len(before['shapes'])}")
    status, job = client.request("GET", f"/api/jobs/{JOB_ID}")
    if status != 200 or job.get("state") == "completed":
        raise RuntimeError("job is missing or completed")
    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"task1_annotations_before_review_sync_{stamp}.json"
    backup.write_text(json.dumps(before) + "\n")
    status, fresh = client.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200 or fresh["shapes"] != before["shapes"]:
        raise RuntimeError("annotations changed after the backup; no update was sent")
    plan = build_plan(catalog, document, before["shapes"])
    result = {
        "backup": str(backup),
        "updates": len(plan["updates"]),
        "fields": plan["field_count"],
        "skipped": plan["skipped"],
        "unchanged": plan["unchanged"],
        "held_additions": plan["held_additions"],
        "problems": [],
    }
    if not plan["updates"]:
        return result
    status, patched = client.request(
        "PATCH",
        f"/api/tasks/{TASK_ID}/annotations?action=update",
        {"version": before.get("version", 0), "tags": [], "shapes": plan["updates"], "tracks": []},
    )
    if status != 200:
        raise RuntimeError(f"update failed HTTP {status}")
    status, after = client.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200:
        raise RuntimeError(f"verification read HTTP {status}")
    after_path = backup_dir / f"task1_annotations_after_review_sync_{stamp}.json"
    after_path.write_text(json.dumps(after) + "\n")
    problems = verify_applied(before, after, plan["updates"])
    status, job_after = client.request("GET", f"/api/jobs/{JOB_ID}")
    if status == 200 and job_after.get("state") == "completed":
        problems.append("job completed")
    result["problems"] = problems
    result["after"] = str(after_path)
    return result


def main(argv: list[str] | None = None) -> int:
    """Dry-run the approved decisions, or apply them when --apply is present."""
    import argparse
    import importlib.util
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description="Synchronize explicitly approved review decisions to local CVAT task 1.")
    parser.add_argument("--apply", action="store_true", help="Write approved attribute values. Omit this for a read-only plan.")
    parser.add_argument("--decisions", type=Path, default=DECISIONS_PATH)
    parser.add_argument("--annotations", type=Path, default=None, help="Annotation snapshot used to describe proposals. Live CVAT is still read before a write.")
    args = parser.parse_args(argv)
    document = load_document(args.decisions)
    snapshot = args.annotations
    if snapshot is None:
        matches = sorted(BACKUP_DIR.glob("task1_annotations_after_metadata359_*.json"))
        if not matches:
            raise SystemExit("no annotation snapshot found")
        snapshot = matches[-1]
    catalog = build_catalog(json.loads(snapshot.read_text()), REVIEW_DIR, load_frame_map())
    spec = importlib.util.spec_from_file_location("cvat_local", "/Users/ameboz/cvat/roadvision_import_tasks.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    env = module.load_env(Path("/Users/ameboz/.cvat-local/admin.env"))
    client = module.Cvat(env["CVAT_URL"], env["CVAT_USERNAME"], env["CVAT_PASSWORD"])
    status, task = client.request("GET", f"/api/tasks/{TASK_ID}")
    if status != 200 or task.get("name") != TASK_NAME:
        raise SystemExit(f"refusing to sync; task HTTP {status}")
    status, live = client.request("GET", f"/api/tasks/{TASK_ID}/annotations")
    if status != 200:
        raise SystemExit(f"annotations HTTP {status}")
    plan = build_plan(catalog, document, live["shapes"])
    print(f"approved shapes {len(plan['updates'])} fields {plan['field_count']} unchanged {len(plan['unchanged'])} skipped {len(plan['skipped'])} held additions {len(plan['held_additions'])}")
    for item in plan["skipped"]:
        print(f"SKIP {item['shape_id']} {item['reason']}")
    for miss in plan["held_additions"]:
        print(f"HOLD miss frame {miss['cvat_frame']} {miss['class_name']} {miss['points']} (not created)")
    if not args.apply:
        print("Dry run only. CVAT was not modified.")
        return 0
    if not plan["updates"]:
        print("No approved attribute changes to write.")
        return 0
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    result = apply_approved(client, catalog, document, BACKUP_DIR, stamp)
    print(f"backup {result['backup']}")
    print(f"updated {result['updates']} fields {result['fields']} problems {len(result['problems'])}")
    for problem in result["problems"]:
        print(f"PROBLEM {problem}")
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
