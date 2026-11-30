"""Compare Person A with Person B and refuse unadjudicated ground truth.

Agreement between two proposals is not adjudication. A scorable row exists
only when Person B records an explicit decision and an approval row.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

from metrics import box_iou  # noqa: E402

ATTRIBUTES = ("lane_membership", "occlusion", "truncation", "difficulty")


class AdjudicationError(Exception):
    """The two passes cannot yet become scorable ground truth."""


def blind_manifest(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Frames for Person B. Scores, boxes, and the other person's decisions are omitted."""

    hidden = {"score", "x1", "y1", "x2", "y2", "label_origin", "track_id", "class_name", "points"}
    return [{key: value for key, value in row.items() if key not in hidden} for row in rows]


def compare_passes(person_a: list[dict], person_b: list[dict], *, iou_threshold: float = 0.50) -> list[dict]:
    """Match boxes on the same source frame. Pending labels never become decisions."""

    disagreements = []
    frames = {(row["video_id"], int(row["source_frame"])) for row in person_a + person_b}
    for video_id, frame in sorted(frames):
        left = [row for row in person_a if row["video_id"] == video_id and int(row["source_frame"]) == frame]
        right = [row for row in person_b if row["video_id"] == video_id and int(row["source_frame"]) == frame]
        pairs, used_left, used_right = _match(left, right, iou_threshold)
        for left_index, right_index in pairs:
            one, two = left[left_index], right[right_index]
            reasons = []
            if one.get("class_name") != two.get("class_name"):
                reasons.append("class")
            for name in ATTRIBUTES:
                if one.get(name) != two.get(name):
                    reasons.append(name)
            if str(one.get("track_id", "")) != str(two.get("track_id", "")):
                reasons.append("track_id")
            if one.get("label_origin") != "adjudicated" and two.get("label_origin") != "adjudicated":
                reasons.append("pending_agreement_is_not_adjudication")
            if reasons:
                disagreements.append({
                    "video_id": video_id,
                    "source_frame": frame,
                    "kind": "matched_difference",
                    "reasons": ",".join(reasons),
                    "person_a_id": one.get("annotation_id", ""),
                    "person_b_id": two.get("annotation_id", ""),
                })
        for index, row in enumerate(left):
            if index not in used_left:
                disagreements.append({
                    "video_id": video_id,
                    "source_frame": frame,
                    "kind": "missing_in_b",
                    "reasons": "object",
                    "person_a_id": row.get("annotation_id", ""),
                    "person_b_id": "",
                })
        for index, row in enumerate(right):
            if index not in used_right:
                disagreements.append({
                    "video_id": video_id,
                    "source_frame": frame,
                    "kind": "extra_in_b",
                    "reasons": "object",
                    "person_a_id": "",
                    "person_b_id": row.get("annotation_id", ""),
                })
    return disagreements


def scorable_rows(
    manifest: list[dict[str, str]],
    resolved: list[dict],
    approvals: list[dict[str, str]],
) -> list[dict]:
    """Return adjudicated rows, or raise when a frame is still open.

    ``resolved`` contains only rows Person B explicitly accepted. A blank
    decision or a model-assisted origin is rejected.
    """

    required = {(row["video_id"], int(row["source_frame"])) for row in manifest}
    approved = set()
    for row in approvals:
        if row.get("approved") != "true" or row.get("exhaustive") != "true" or not row.get("adjudicator_id", "").strip():
            continue
        if row.get("split") == "test":
            raise AdjudicationError("a test frame cannot be approved here")
        approved.add((row["video_id"], int(row["frame_index"])))
    missing = sorted(required - approved)
    if missing:
        raise AdjudicationError(f"missing approval for {missing[:3]}")
    extra = sorted(approved - required)
    if extra:
        raise AdjudicationError(f"approval outside the 39-frame subset: {extra[:3]}")
    output = []
    covered = set()
    for row in resolved:
        key = (row["video_id"], int(row["source_frame"]))
        if key not in required:
            raise AdjudicationError(f"resolved object outside the subset: {key}")
        if row.get("decision", "").strip() not in {"accept_a", "accept_b", "redraw"}:
            raise AdjudicationError(f"unresolved disagreement on {key}")
        if row.get("label_origin") != "adjudicated" or not str(row.get("adjudication_id", "")).strip():
            raise AdjudicationError(f"{key} is not an adjudicated row")
        if row.get("label_origin") == "model_assisted_pending":
            raise AdjudicationError("model-assisted row reached the scorable set")
        for name in ATTRIBUTES:
            if row.get(name) in (None, "", "__undefined__"):
                raise AdjudicationError(f"{key} is missing {name}")
        covered.add(key)
        output.append(row)
    silent = sorted(required - covered)
    # An approved frame may contain zero objects. Coverage of objects is not
    # required for an empty exhaustive frame. Missing approval was already refused.
    del silent
    return output


def write_disagreements(path: Path, rows: list[dict]) -> None:
    fields = ("video_id", "source_frame", "kind", "reasons", "person_a_id", "person_b_id", "decision", "adjudicator_id")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fields})


def _match(left: list[dict], right: list[dict], iou_threshold: float) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    candidates = []
    for left_index, one in enumerate(left):
        for right_index, two in enumerate(right):
            overlap = box_iou(_box(one), _box(two))
            if overlap >= iou_threshold:
                candidates.append((overlap, left_index, right_index))
    candidates.sort(reverse=True)
    used_left, used_right, pairs = set(), set(), []
    for _overlap, left_index, right_index in candidates:
        if left_index in used_left or right_index in used_right:
            continue
        used_left.add(left_index)
        used_right.add(right_index)
        pairs.append((left_index, right_index))
    return pairs, used_left, used_right


def _box(row: dict) -> tuple[float, float, float, float]:
    return (float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"]))


def frame_blockers(frame_count: int, shapes: list[dict], exhaustive_frames: set[int]) -> dict[int, list[str]]:
    """Reasons a Person A frame is not finished. Visiting a frame is not one of them."""

    blockers = {frame: [] for frame in range(frame_count)}
    for frame in range(frame_count):
        if frame not in exhaustive_frames:
            blockers[frame].append("no exhaustive scan")
    for shape in shapes:
        frame = int(shape["frame"])
        if frame not in blockers:
            blockers[frame] = ["frame outside the task"]
            continue
        x1, y1, x2, y2 = shape["points"][0], shape["points"][1], shape["points"][2], shape["points"][3]
        if not (x2 > x1 and y2 > y1):
            blockers[frame].append(f"shape {shape['id']} has an invalid box")
        attributes = {item["name"]: item["value"] for item in shape.get("attributes", [])}
        for name in ATTRIBUTES:
            if attributes.get(name) in (None, "", "__undefined__"):
                blockers[frame].append(f"shape {shape['id']} missing {name}")
                break
        if attributes.get("occlusion") == "none" and shape.get("occluded") is True:
            blockers[frame].append(f"shape {shape['id']} occlusion checkbox conflicts")
        if attributes.get("occlusion") in {"partial", "heavy"} and shape.get("occluded") is False:
            blockers[frame].append(f"shape {shape['id']} occlusion checkbox conflicts")
    return {frame: reasons for frame, reasons in blockers.items() if reasons}
