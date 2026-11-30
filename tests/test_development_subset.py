"""Development-subset gates. No CVAT server and no model."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from adjudicate_subset import (  # noqa: E402
    AdjudicationError,
    blind_manifest,
    compare_passes,
    frame_blockers,
    scorable_rows,
)
from development_subset_audit import audit_repository, audit_subset, load_manifest  # noqa: E402
from score_evaluation import ScoreRefusal, score_tables  # noqa: E402


def _object(**extra):
    row = {
        "video_id": "rv-seq-05",
        "source_frame": 40,
        "annotation_id": "a1",
        "class_name": "car",
        "x1": 0, "y1": 0, "x2": 20, "y2": 20,
        "lane_membership": "IN_LANE",
        "occlusion": "none",
        "truncation": "none",
        "difficulty": "normal",
        "track_id": "1",
        "label_origin": "model_assisted_pending",
        "score": 0.9,
    }
    row.update(extra)
    return row


def test_repository_subset_matches_the_freeze():
    assert audit_repository() == []
    rows = load_manifest()
    assert len(rows) == 39
    assert manifest_has_no_test(rows)


def manifest_has_no_test(rows):
    return all(row["split"] in {"train", "validation"} for row in rows)


def test_person_b_manifest_hides_proposals_and_scores():
    hidden = blind_manifest([_object()])
    assert "score" not in hidden[0]
    assert "x1" not in hidden[0]
    assert hidden[0]["source_frame"] == 40


def test_pending_agreement_is_not_adjudication_and_blanks_are_refused():
    left = [_object()]
    right = [_object(annotation_id="b1", label_origin="manual")]
    found = compare_passes(left, right)
    assert any("pending_agreement_is_not_adjudication" in row["reasons"] for row in found)
    manifest = [{"video_id": "rv-seq-05", "source_frame": "40", "role": "detection", "split": "train"}]
    approvals = [{
        "video_id": "rv-seq-05", "frame_index": "40", "exhaustive": "true",
        "approved": "true", "adjudicator_id": "ann-b", "split": "train",
    }]
    try:
        scorable_rows(manifest, [{**right[0], "decision": "", "source_frame": 40}], approvals)
        raise AssertionError("a blank decision was accepted")
    except AdjudicationError:
        pass
    accepted = {**right[0], "decision": "accept_b", "label_origin": "adjudicated", "adjudication_id": "adj-1", "source_frame": 40}
    assert scorable_rows(manifest, [accepted], approvals)[0]["adjudication_id"] == "adj-1"


def test_missing_approval_and_a_test_frame_are_rejected():
    manifest = [{"video_id": "rv-seq-05", "source_frame": "40", "split": "train"}]
    try:
        scorable_rows(manifest, [], [])
        raise AssertionError("a missing frame was scored")
    except AdjudicationError as exc:
        assert "missing approval" in str(exc)
    try:
        scorable_rows(manifest, [], [{
            "video_id": "rv-seq-01", "frame_index": "40", "exhaustive": "true",
            "approved": "true", "adjudicator_id": "ann-b", "split": "test",
        }])
        raise AssertionError("a test frame was approved")
    except AdjudicationError as exc:
        assert "test" in str(exc)


def test_unadjudicated_cvat_rows_cannot_be_scored():
    manifest = [{
        "dataset_version": "0.1.0", "video_id": "rv-seq-05", "split": "train",
    }]
    annotations = [{
        "video_id": "rv-seq-05", "frame_index": "40", "kind": "object",
        "label_origin": "model_assisted_pending", "annotation_id": "s1",
        "class_name": "car", "x1": "0", "y1": "0", "x2": "20", "y2": "20",
        "lane_membership": "IN_LANE", "track_id": "1",
    }]
    approvals = [{
        "video_id": "rv-seq-05", "frame_index": "40", "exhaustive": "true",
        "approved": "true", "adjudicator_id": "ann-b",
    }]
    try:
        score_tables(manifest, annotations, [], approvals)
        raise AssertionError("model-assisted ground truth was scored")
    except ScoreRefusal:
        pass


def test_a_frame_without_an_exhaustive_scan_stays_open():
    blockers = frame_blockers(1, [{
        "id": 1, "frame": 0, "points": [0, 0, 10, 10], "occluded": False,
        "attributes": [
            {"name": "lane_membership", "value": "IN_LANE"},
            {"name": "occlusion", "value": "none"},
            {"name": "truncation", "value": "none"},
            {"name": "difficulty", "value": "normal"},
        ],
    }], set())
    assert blockers[0] == ["no exhaustive scan"]


def test_config_record_is_present_and_has_not_been_scored():
    document = json.loads((ROOT / "evaluation" / "development_eval_config.json").read_text())
    assert document["status"] == "configuration_recorded_metrics_not_run"
    assert document["held_out_test"] == "not used"
    assert document["subset_manifest_sha256"]
    assert document["detector"]["confidence"] == 0.25


def test_source_frame_mapping_matches_the_manifest_order():
    mapped = list(csv.DictReader((ROOT / "evaluation" / "development_subset_frame_map.csv").open()))
    person_a = [row for row in mapped if row["person"] == "a" and row["role"] == "detection"]
    manifest = [row for row in load_manifest() if row["role"] == "detection"]
    assert [row["source_frame"] for row in person_a] == [row["source_frame"] for row in manifest]
    assert audit_subset_frame_numbers(person_a)


def audit_subset_frame_numbers(rows):
    return [int(row["subset_frame"]) for row in rows] == list(range(len(rows)))
