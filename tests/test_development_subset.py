"""Development-subset gates. No CVAT server and no model."""

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from adjudicate_subset import (  # noqa: E402
    AdjudicationError,
    blind_manifest,
    compare_passes,
    frame_blockers,
    scorable_rows,
)
from development_subset_audit import (  # noqa: E402
    audit_repository,
    audit_subset,
    audit_tracked_subset,
    load_manifest,
    local_media_absent,
)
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


def test_tracked_subset_matches_the_freeze():
    rows = load_manifest()
    assert audit_tracked_subset() == []
    assert len(rows) == 39
    assert manifest_has_no_test(rows)


@pytest.mark.skipif(
    local_media_absent(),
    reason="extracted frames and extraction manifests are not in this checkout",
)
def test_repository_subset_matches_the_freeze():
    assert audit_repository() == []


def test_local_media_is_absent_only_when_every_required_file_is_missing(tmp_path):
    root = tmp_path
    freeze_dir = root / "evaluation" / "freeze"
    freeze_dir.mkdir(parents=True)
    (freeze_dir / "independent_dataset_freeze.json").write_text(json.dumps({
        "sequences": [{"video_id": "rv-seq-05"}],
    }))
    (root / "evaluation" / "development_subset_manifest.csv").write_text(
        "relative_path\n"
        "data/evaluation/prepared/rv-seq-05/detection_frames/rv-seq-05_source_000040.png\n"
    )
    assert local_media_absent(root)

    image = root / "data/evaluation/prepared/rv-seq-05/detection_frames/rv-seq-05_source_000040.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"not a real frame")
    assert local_media_absent(root) is False


def test_a_present_extraction_row_with_the_wrong_size_fails():
    row = {
        "video_id": "rv-seq-05",
        "split": "train",
        "role": "detection",
        "source_frame": "40",
        "relative_path": "data/evaluation/prepared/rv-seq-05/detection_frames/rv-seq-05_source_000040.png",
        "width": "1920",
        "height": "1080",
    }
    freeze = {"freeze_id": "independent-0.1.0-freeze-1", "status": "frozen", "sequences": [
        {"video_id": "rv-seq-05", "split": "train"},
    ]}
    task_frames = [{"video_id": "rv-seq-05", "role": "detection", "source_frame": "40", "split": "train"}]
    extraction = [{
        "video_id": "rv-seq-05", "role": "detection", "source_frame": "40",
        "width": "100", "height": "100", "filename": "rv-seq-05_source_000040.png",
    }]
    issues = audit_subset(
        [row],
        freeze=freeze,
        extraction_rows=extraction,
        task_frames=task_frames,
        files_present={row["relative_path"]: True},
    )
    assert any("size does not match" in issue for issue in issues)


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
