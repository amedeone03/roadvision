"""Structural annotation checks. No server and no model."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from annotation_qc import box_issues, duplicate_issues, evaluable, freeze_issues  # noqa: E402


def _row(**extra):
    row = {
        "video_id": "rv-seq-05",
        "frame": 6,
        "id": 1,
        "kind": "object",
        "class_name": "car",
        "x1": 10,
        "y1": 10,
        "x2": 40,
        "y2": 30,
        "occlusion": "none",
        "truncation": "none",
        "difficulty": "normal",
        "lane_membership": "UNDETERMINABLE",
        "label_origin": "model_assisted_pending",
        "occluded": False,
    }
    row.update(extra)
    return row


def test_a_complete_model_assisted_box_has_no_structural_issue():
    assert box_issues(_row(), width=1164, height=874) == []


def test_missing_attribute_occlusion_conflict_and_bad_geometry_are_reported():
    issues = box_issues(
        _row(id=2, occlusion="partial", occluded=False, lane_membership="__undefined__", x2=5),
        width=100,
        height=100,
    )
    text = " ".join(issues)
    assert "lane_membership is missing" in text
    assert "occlusion partial" in text
    assert "outside" in text


def test_duplicate_boxes_are_reported_and_different_classes_are_not():
    left = _row(id=1)
    right = _row(id=2, x1=12, y1=12, x2=42, y2=32)
    truck = _row(id=3, class_name="truck")
    assert len(duplicate_issues([left, right])) == 1
    assert duplicate_issues([left, truck]) == []


def test_only_manual_and_adjudicated_exhaustive_rows_are_evaluable():
    assert evaluable(_row(label_origin="manual", exhaustive=True)) is True
    assert evaluable(_row(label_origin="adjudicated", exhaustive=True)) is True
    assert evaluable(_row(label_origin="model_assisted_pending", exhaustive=True)) is False
    assert evaluable(_row(label_origin="manual", exhaustive=False)) is False


def test_freeze_record_still_matches_the_named_files():
    issues = freeze_issues()
    assert not any("hash does not match" in issue for issue in issues)
    record = json.loads((ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json").read_text())
    assert record["freeze_id"] == "independent-0.1.0-freeze-1"
    assert record["sampling_seed"] == 20261122
