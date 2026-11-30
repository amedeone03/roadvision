"""Person B comparison and adjudication. No CVAT connection and no scoring."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from adjudicate_subset import scorable_rows  # noqa: E402
from person_b_review import (  # noqa: E402
    approve_agreements,
    compact_report,
    empty_resolution,
    finalize_tables,
    set_adjudicator,
    set_resolution,
)


def _box(**extra):
    row = {
        "video_id": "rv-seq-05", "source_frame": 400, "role": "tracking", "split": "train",
        "annotation_id": "a1", "class_name": "car",
        "x1": 0, "y1": 0, "x2": 20, "y2": 20,
        "lane_membership": "IN_LANE", "occlusion": "none", "truncation": "none", "difficulty": "normal",
        "track_id": "1", "label_origin": "model_assisted_pending",
        "image": "data/evaluation/prepared/rv-seq-05/tracking_frames/frame.png",
        "width": 100, "height": 100, "subset_frame": 0,
    }
    row.update(extra)
    return row


def test_matching_boxes_stay_unadjudicated_and_a_loose_box_is_separate():
    agreed = compact_report([_box()], [_box(annotation_id="b1", label_origin="manual", track_id="7")])
    assert agreed["disagreements"] == []
    assert agreed["agreements"][0]["adjudicated"] is False
    assert "pending_agreement_is_not_adjudication" not in agreed["agreements"][0]["reasons"]
    loose = compact_report(
        [_box()],
        [_box(annotation_id="b1", label_origin="manual", y2=14)],
    )
    assert loose["agreements"] == []
    assert loose["disagreements"][0]["reasons"] == ["geometry"]


def test_a_split_identity_is_listed_and_a_consistent_renumbering_is_not():
    left = [_box(annotation_id="a1", track_id="1"), _box(annotation_id="a2", track_id="2", x1=40, x2=60)]
    consistent = [
        _box(annotation_id="b1", track_id="8", label_origin="manual"),
        _box(annotation_id="b2", track_id="9", label_origin="manual", x1=40, x2=60),
    ]
    assert compact_report(left, consistent)["disagreements"] == []
    split = [
        _box(annotation_id="b1", track_id="8", label_origin="manual"),
        _box(annotation_id="b2", track_id="8", label_origin="manual", x1=40, x2=60),
    ]
    found = compact_report(left, split)["disagreements"]
    assert len(found) == 2
    assert all("track_id" in item["reasons"] for item in found)


def test_an_attribute_difference_and_a_missed_object_are_the_only_open_items():
    report = compact_report(
        [_box(), _box(annotation_id="only-a", source_frame=401, subset_frame=1, x1=30, x2=50)],
        [_box(annotation_id="b1", label_origin="manual", lane_membership="OUT_LANE")],
    )
    kinds = sorted(item["kind"] for item in report["disagreements"])
    assert kinds == ["matched_difference", "missing_in_b"]
    matched = next(item for item in report["disagreements"] if item["kind"] == "matched_difference")
    assert matched["reasons"] == ["lane_membership"]
    assert report["agreements"] == []


def test_agreements_require_a_recorded_approval_and_do_not_score():
    report = compact_report([_box()], [_box(annotation_id="b1", label_origin="manual")])
    document = empty_resolution(report, forbidden_ids=("amedeo",))
    try:
        approve_agreements(document, confirm=False, adjudicator_id="person-b")
        raise AssertionError("an unconfirmed agreement was approved")
    except ValueError:
        pass
    assert document["agreements_approved"] is False
    try:
        set_adjudicator(document, "Amedeo")
        raise AssertionError("Person A was accepted as Person B")
    except ValueError:
        pass
    approve_agreements(document, confirm=True, adjudicator_id="person-b")
    manifest = [{"video_id": "rv-seq-05", "source_frame": "400", "split": "train"}]
    objects, approvals = finalize_tables(document, manifest)
    assert objects[0]["label_origin"] == "adjudicated"
    assert objects[0]["adjudicator_id"] == "person-b"
    assert scorable_rows(manifest, objects, approvals)[0]["decision"] == "accept_a"
    assert document["adjudicated"] is False


def test_a_missing_decision_blocks_the_approval_tables():
    report = compact_report([_box()], [])
    document = empty_resolution(report, forbidden_ids=("amedeo",))
    approve_agreements(document, confirm=True, adjudicator_id="person-b")
    manifest = [{"video_id": "rv-seq-05", "source_frame": "400", "split": "train"}]
    try:
        finalize_tables(document, manifest)
        raise AssertionError("an open disagreement produced approval tables")
    except ValueError:
        pass
    set_resolution(document, document["items"][0]["item_id"], "accept_b")
    objects, _approvals = finalize_tables(document, manifest)
    assert objects == []


def test_rejecting_an_extra_object_drops_it_and_redraw_keeps_the_entered_box():
    report = compact_report([], [_box(annotation_id="b1", label_origin="manual")])
    document = empty_resolution(report)
    set_adjudicator(document, "person-b")
    set_resolution(document, document["items"][0]["item_id"], "accept_a")
    approve_agreements(document, confirm=True, adjudicator_id="person-b")
    objects, _approvals = finalize_tables(document, [{"video_id": "rv-seq-05", "source_frame": "400", "split": "train"}])
    assert objects == []
    set_resolution(document, document["items"][0]["item_id"], "redraw", {
        "class_name": "car", "x1": 1, "y1": 2, "x2": 8, "y2": 9,
        "lane_membership": "UNDETERMINABLE", "occlusion": "none", "truncation": "none",
        "difficulty": "normal", "track_id": "4",
    })
    objects, _approvals = finalize_tables(document, [{"video_id": "rv-seq-05", "source_frame": "400", "split": "train"}])
    assert objects[0]["x1"] == 1 and objects[0]["track_id"] == "4"
    assert objects[0]["label_origin"] == "adjudicated"
