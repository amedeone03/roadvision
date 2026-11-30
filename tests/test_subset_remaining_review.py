"""Remaining Person A review. No server and no images."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from subset_remaining_review import (  # noqa: E402
    approve_group,
    build_items,
    classify_item,
    empty_document,
    set_decision,
    set_exhaustiveness,
)


def _shape(task, frame, shape_id, box, group=0):
    return {"task_id": task, "frame": frame, "id": shape_id, "points": list(box), "group": group}


def _frame(task, subset, source, role="detection", width=100, height=100):
    return {
        "task_id": task, "subset_frame": subset, "source_frame": source,
        "role": role, "video_id": "rv-seq-05", "width": width, "height": height,
    }


def test_batches_are_separate_from_uncertain_cases_and_lane_has_no_suggestion():
    assert classify_item("truncation_near_border", (12, 30, 40, 50), 100, 100) == ("batch_truncation_none", "none")
    assert classify_item("truncation_near_border", (4, 30, 40, 50), 100, 100) == ("individual_truncation", "")
    assert classify_item("difficulty_uncertain", (0, 0, 30, 50), 100, 100) == ("batch_small_difficult", "difficult")
    assert classify_item("difficulty_uncertain", (0, 0, 50, 80), 100, 100) == ("individual_difficulty", "")
    assert classify_item("lane_no_supported_evidence", (0, 0, 10, 10), 100, 100) == ("individual_lane", "")
    assert classify_item("occlusion_overlap", (0, 0, 10, 10), 100, 100) == ("individual_occlusion", "")


def test_empty_frames_are_included_and_attribute_approval_is_not_exhaustive():
    shapes = [_shape(11, 1, 5, (12, 20, 40, 50))]
    flags = [{"task_id": 11, "shape_id": 5, "flags": ["truncation_near_border"]}]
    frames = [_frame(11, 0, 90), _frame(11, 1, 100)]
    items = build_items(shapes, flags, frames)
    assert any(item["group"] == "empty_frame" and item["source_frame"] == 90 for item in items)
    document = empty_document(items)
    target = next(item["item_id"] for item in items if item["group"] == "batch_truncation_none")
    approve_group(document, [target], confirm=True)
    assert document["exhaustiveness"] == {}
    assert document["items"][0]["adjudicated"] is False or all(item["adjudicated"] is False for item in document["items"])
    saved = next(item for item in document["items"] if item["item_id"] == target)
    assert saved["decision"] == "none"
    assert saved["task_id"] == 11 and saved["shape_id"] == 5


def test_a_group_without_confirmation_writes_nothing():
    item = {
        "item_id": "11:5:truncation", "task_id": 11, "subset_frame": 1, "source_frame": 100,
        "shape_id": 5, "attribute": "truncation", "group": "batch_truncation_none",
        "suggestion": "none", "decision": "", "adjudicated": False, "label_origin": "model_assisted_pending",
    }
    document = empty_document([item])
    try:
        approve_group(document, [item["item_id"]], confirm=False)
        raise AssertionError("an unconfirmed batch was written")
    except ValueError:
        pass
    assert document["items"][0]["decision"] == ""
    assert document["exhaustiveness"] == {}


def test_exhaustiveness_is_explicit_and_lane_cannot_be_invented():
    item = {
        "item_id": "13:9:lane_membership", "task_id": 13, "subset_frame": 2, "source_frame": 402,
        "shape_id": 9, "track_group": 3, "attribute": "lane_membership", "group": "individual_lane",
        "suggestion": "", "decision": "", "adjudicated": False, "label_origin": "model_assisted_pending",
    }
    document = empty_document([item])
    try:
        approve_group(document, [item["item_id"]], confirm=True)
        raise AssertionError("lane was approved without a suggestion")
    except ValueError:
        pass
    set_decision(document, item["item_id"], "UNDETERMINABLE")
    assert document["exhaustiveness"] == {}
    set_exhaustiveness(document, 13, 2, 402, confirmed=True)
    assert document["exhaustiveness"]["13:2"]["adjudicated"] is False
    assert document["exhaustive"] is False
    set_exhaustiveness(document, 13, 2, 402, confirmed=False)
    assert document["exhaustiveness"] == {}
