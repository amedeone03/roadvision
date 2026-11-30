"""Automated second pass and proxy metrics. No CVAT connection and no model."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from automated_second_pass import propose_attributes  # noqa: E402
from person_b_review import compact_report, comparison_summary  # noqa: E402
from proxy_development_subset import BANNER, proxy_tables  # noqa: E402
from score_evaluation import ScoreRefusal, score_tables  # noqa: E402


def _box(**extra):
    row = {
        "video_id": "rv-seq-05", "source_frame": 400, "role": "tracking", "split": "train",
        "annotation_id": "a", "class_name": "car",
        "x1": 0, "y1": 0, "x2": 80, "y2": 40,
        "lane_membership": "IN_LANE", "occlusion": "none", "truncation": "none", "difficulty": "normal",
        "track_id": "1", "label_origin": "model_assisted_pending", "score": 0.9,
    }
    row.update(extra)
    return row


def test_lane_is_undeterminable_and_overlap_stays_unresolved():
    values, unresolved = propose_attributes((30, 30, 90, 90), [], 200, 200)
    assert values["lane_membership"] == "UNDETERMINABLE"
    assert "lane_no_independent_evidence" in unresolved
    assert values["occlusion"] == "none" and values["truncation"] == "none" and values["difficulty"] == "normal"
    overlapped, flags = propose_attributes((0, 0, 50, 50), [(10, 10, 60, 60)], 200, 200)
    assert "occlusion" not in overlapped
    assert "occlusion_overlap" in flags


def test_agreement_with_the_automated_pass_is_not_verification():
    report = compact_report(
        [_box()],
        [_box(annotation_id="b", label_origin="automated_second_pass", lane_membership="UNDETERMINABLE")],
    )
    summary = comparison_summary(report)
    assert summary["adjudicated"] is False
    assert summary["lane_membership"] == 1
    assert summary["agreements"] == 0
    assert "NOT INDEPENDENT VERIFICATION" in summary["banner"]


def test_proxy_metrics_keep_the_reference_origin_and_reject_a_test_frame():
    reference = [_box()]
    prediction = [_box(label_origin="roadvision_prediction", lane="IN_LANE", score=0.8)]
    table = proxy_tables(reference, prediction, role="tracking", video_id="rv-seq-05")
    assert table["banner"] == BANNER
    assert table["verified"] is False
    assert table["reference_origin"] == ["model_assisted_pending"]
    assert table["detection"]["tp"] == 1
    try:
        proxy_tables([_box(split="test", video_id="rv-seq-01")], [], role="detection", video_id="rv-seq-01")
        raise AssertionError("a test frame was scored")
    except ValueError as exc:
        assert "test" in str(exc)


def test_the_verified_gate_still_refuses_model_assisted_labels():
    try:
        score_tables(
            [{"video_id": "rv-seq-05", "split": "train"}],
            [{
                "video_id": "rv-seq-05", "frame_index": "400", "kind": "object",
                "label_origin": "model_assisted_pending", "annotation_id": "s1",
                "class_name": "car", "x1": "0", "y1": "0", "x2": "20", "y2": "20",
                "lane_membership": "IN_LANE", "track_id": "1",
            }],
            [],
            [{
                "video_id": "rv-seq-05", "frame_index": "400", "exhaustive": "true",
                "approved": "true", "adjudicator_id": "person-b",
            }],
        )
        raise AssertionError("model-assisted ground truth was scored")
    except ScoreRefusal:
        pass
