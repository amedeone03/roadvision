"""Person A remaining-decision sync. No CVAT connection."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from subset_remaining_review import empty_document, set_decision, set_exhaustiveness  # noqa: E402
from sync_person_a_remaining import plan_task, shape_update, validate_document, verify_applied  # noqa: E402


def _shape(shape_id=5, lane="__undefined__", occlusion="none", occluded=False):
    return {
        "id": shape_id, "label_id": 73, "type": "rectangle", "frame": 1, "group": 4,
        "source": "auto", "score": 0.42, "occluded": occluded, "outside": False,
        "z_order": 0, "rotation": 0.0, "points": [10.0, 20.0, 30.0, 40.0],
        "attributes": [
            {"spec_id": 1, "value": lane},
            {"spec_id": 2, "value": occlusion},
            {"spec_id": 3, "value": "none"},
            {"spec_id": 4, "value": "normal"},
        ],
    }


def _rows():
    rows = []
    for frame, source in enumerate((90, 832)):
        rows.append({
            "person": "a", "role": "detection", "subset_frame": str(frame),
            "video_id": "rv-seq-03", "source_frame": str(source),
        })
    rows.append({
        "person": "a", "role": "tracking", "subset_frame": "0",
        "video_id": "rv-seq-05", "source_frame": "400",
    })
    return rows


def _document():
    item = {
        "item_id": "11:5:lane_membership", "task_id": 11, "subset_frame": 1, "source_frame": 832,
        "video_id": "rv-seq-03", "shape_id": 5, "attribute": "lane_membership",
        "decision": "", "adjudicated": False, "label_origin": "model_assisted_pending",
    }
    empty = {
        "item_id": "11:0:empty", "task_id": 11, "subset_frame": 0, "source_frame": 90,
        "video_id": "rv-seq-03", "shape_id": None, "attribute": "empty_frame",
        "decision": "", "adjudicated": False, "label_origin": "model_assisted_pending",
    }
    return empty_document([item, empty])


NAMES = {1: "lane_membership", 2: "occlusion", 3: "truncation", 4: "difficulty"}


def test_a_saved_lane_is_written_without_changing_the_box():
    document = _document()
    set_decision(document, "11:5:lane_membership", "OUT_LANE")
    edited = shape_update(_shape(), NAMES, {"lane_membership": "OUT_LANE"})
    assert edited["points"] == [10.0, 20.0, 30.0, 40.0]
    assert edited["source"] == "auto" and edited["group"] == 4 and edited["label_id"] == 73
    assert edited["attributes"][0]["value"] == "OUT_LANE"
    assert edited["attributes"][1]["value"] == "none"
    assert shape_update(_shape(lane="OUT_LANE"), NAMES, {"lane_membership": "OUT_LANE"}) is None


def test_a_blank_decision_does_not_invent_a_value_or_a_scan():
    document = _document()
    plan = plan_task(document, 11, {"shapes": [_shape()], "tags": []}, NAMES, 78)
    assert plan["updates"] == [] and plan["tags"] == []
    problems = validate_document(document, _rows())
    assert any("11:5:lane_membership" in problem for problem in problems)
    assert any("11:0" in problem for problem in problems)


def test_attribute_approval_does_not_create_an_exhaustive_tag():
    document = _document()
    set_decision(document, "11:5:lane_membership", "IN_LANE")
    plan = plan_task(document, 11, {"shapes": [_shape()], "tags": []}, NAMES, 78)
    assert len(plan["updates"]) == 1 and plan["tags"] == []
    set_exhaustiveness(document, 11, 0, 90, confirmed=True)
    tagged = plan_task(document, 11, {"shapes": [_shape()], "tags": []}, NAMES, 78)
    assert [tag["frame"] for tag in tagged["tags"]] == [0]
    assert all(tag["source"] == "manual" for tag in tagged["tags"])
    skipped = plan_task(document, 11, {"shapes": [], "tags": [{"frame": 0, "label_id": 78}]}, NAMES, 78)
    assert skipped["tags"] == []


def test_an_existing_concrete_value_is_not_replaced():
    try:
        shape_update(_shape(lane="IN_LANE"), NAMES, {"lane_membership": "OUT_LANE"})
        raise AssertionError("an existing lane was replaced")
    except ValueError:
        pass


def test_partial_occlusion_sets_the_checkbox_and_verification_rejects_drift():
    edited = shape_update(_shape(occlusion="__undefined__"), NAMES, {"occlusion": "partial"})
    assert edited["occluded"] is True
    assert edited["attributes"][1]["value"] == "partial"
    before = {"shapes": [_shape()], "tags": [], "tracks": []}
    after = {"shapes": [edited], "tags": [], "tracks": []}
    assert verify_applied(before, after, [edited], []) == []
    drifted = dict(edited)
    drifted["source"] = "manual"
    assert verify_applied(before, after | {"shapes": [drifted]}, [edited], [])
