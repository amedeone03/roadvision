"""Known metric values. No dataset and no model."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from tracking_draft import link_tracks, track_structure_issues  # noqa: E402
from metrics import (  # noqa: E402
    average_precision,
    count_detections,
    lane_association,
    mean_average_precision,
    mean_hota,
    precision_recall_f1,
    tracking_counts,
)


def _box(frame, class_name, box, **extra):
    item = {"frame": frame, "class_name": class_name, "box": box}
    item.update(extra)
    return item


def test_perfect_detection_is_one():
    gt = [_box(1, "car", (0, 0, 10, 10))]
    pred = [_box(1, "car", (0, 0, 10, 10), score=0.9)]
    counts = count_detections(gt, pred)
    assert counts == {"tp": 1, "fp": 0, "fn": 0}
    assert precision_recall_f1(counts) == {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    assert average_precision(gt, pred, class_name="car") == 1.0


def test_low_overlap_is_a_miss_and_a_false_positive():
    gt = [_box(1, "car", (0, 0, 10, 10))]
    pred = [_box(1, "car", (6, 6, 16, 16), score=0.9)]
    counts = count_detections(gt, pred)
    assert counts == {"tp": 0, "fp": 1, "fn": 1}
    scores = precision_recall_f1(counts)
    assert scores["precision"] == 0.0
    assert scores["recall"] == 0.0
    assert average_precision(gt, pred, class_name="car") == 0.0


def test_ignore_region_removes_the_false_positive():
    gt = [{"frame": 1, "kind": "ignore_region", "class_name": "car", "box": (0, 0, 10, 10)}]
    pred = [_box(1, "car", (1, 1, 9, 9), score=0.4)]
    counts = count_detections(gt, pred)
    assert counts == {"tp": 0, "fp": 0, "fn": 0}
    assert precision_recall_f1(counts)["precision"] is None


def test_class_mismatch_is_not_a_true_positive():
    gt = [_box(1, "car", (0, 0, 10, 10))]
    pred = [_box(1, "truck", (0, 0, 10, 10), score=0.99)]
    assert count_detections(gt, pred) == {"tp": 0, "fp": 1, "fn": 1}


def test_one_hit_and_one_miss_ap_is_the_half_recall_envelope():
    gt = [
        _box(1, "car", (0, 0, 10, 10)),
        _box(1, "car", (20, 20, 30, 30)),
    ]
    pred = [_box(1, "car", (0, 0, 10, 10), score=0.95)]
    # One true positive and one false negative. Precision stays 1 while recall reaches 0.5.
    # The 101-point curve is 1.0 for the 51 recall targets through 0.50, then 0.
    assert average_precision(gt, pred, class_name="car") == 51 / 101
    summary = mean_average_precision(gt, pred)
    assert summary["car"] == 51 / 101
    assert summary["map"] == 51 / 101


def test_map_averages_classes_and_iou_thresholds():
    gt = [_box(1, "car", (0, 0, 10, 10)), _box(1, "truck", (30, 30, 40, 40))]
    pred = [
        _box(1, "car", (0, 0, 10, 10), score=0.8),
        _box(1, "truck", (30, 30, 40, 40), score=0.7),
    ]
    summary = mean_average_precision(gt, pred, iou_thresholds=(0.50, 0.75))
    assert summary["car"] == 1.0
    assert summary["truck"] == 1.0
    assert summary["map"] == 1.0


def test_perfect_track_scores_one_and_a_switch_is_counted():
    gt = [
        _box(1, "car", (0, 0, 10, 10), track_id="g"),
        _box(2, "car", (0, 0, 10, 10), track_id="g"),
    ]
    perfect = [
        _box(1, "car", (0, 0, 10, 10), track_id="p", score=0.9),
        _box(2, "car", (0, 0, 10, 10), track_id="p", score=0.9),
    ]
    perfect_scores = tracking_counts(gt, perfect)
    assert perfect_scores["idf1"] == 1.0
    assert perfect_scores["identity_switches"] == 0
    assert perfect_scores["fragmentations"] == 0
    assert perfect_scores["hota"] == 1.0
    assert mean_hota(gt, perfect) == 1.0

    switched = [
        _box(1, "car", (0, 0, 10, 10), track_id="a", score=0.9),
        _box(2, "car", (0, 0, 10, 10), track_id="b", score=0.9),
    ]
    switched_scores = tracking_counts(gt, switched)
    assert switched_scores["identity_switches"] == 1
    assert switched_scores["fragmentations"] == 0
    assert switched_scores["idf1"] == 0.5
    assert abs(switched_scores["hota"] - (0.5 ** 0.5)) < 1e-9


def test_a_gap_fragments_the_track():
    gt = [_box(frame, "car", (0, 0, 10, 10), track_id="g") for frame in (1, 2, 3)]
    pred = [
        _box(1, "car", (0, 0, 10, 10), track_id="p", score=0.9),
        _box(3, "car", (0, 0, 10, 10), track_id="p", score=0.9),
    ]
    scores = tracking_counts(gt, pred)
    assert scores["fragmentations"] == 1
    assert scores["identity_switches"] == 0
    assert scores["fn"] == 1


def test_lane_metrics_follow_the_protocol():
    pairs = [
        ("IN_LANE", "IN_LANE"),
        ("IN_LANE", "UNKNOWN"),
        ("OUT_LANE", "OUT_LANE"),
        ("UNDETERMINABLE", "UNKNOWN"),
    ]
    result = lane_association(pairs)
    assert result["strict_accuracy"] == 2 / 3
    assert result["definite_coverage"] == 2 / 3
    assert result["selective_accuracy"] == 1.0
    assert result["confusion"]["UNDETERMINABLE"]["UNKNOWN"] == 1
    assert result["confusion"]["IN_LANE"]["UNKNOWN"] == 1


def test_score_order_keeps_the_match_one_to_one():
    gt = [
        _box(1, "car", (0, 0, 10, 10)),
        _box(1, "car", (5, 0, 15, 10)),
    ]
    pred = [
        _box(1, "car", (0, 0, 10, 10), score=0.2),
        _box(1, "car", (2, 0, 12, 10), score=0.9),
    ]
    # The higher score claims the first ground-truth box. The low score then
    # has no remaining match above 0.50, so it is a false positive.
    assert count_detections(gt, pred) == {"tp": 1, "fp": 1, "fn": 1}


def test_an_absent_class_is_not_a_zero_ap_and_an_empty_frame_is_a_false_positive():
    gt = [_box(1, "car", (0, 0, 10, 10))]
    pred = [
        _box(1, "car", (0, 0, 10, 10), score=0.8),
        _box(2, "car", (0, 0, 10, 10), score=0.4),
    ]
    assert average_precision(gt, pred, class_name="bus") is None
    assert count_detections(gt, pred)["fp"] == 1
    assert mean_average_precision(gt, [_box(1, "car", (0, 0, 10, 10), score=0.8)])["map"] == 1.0


def test_exact_half_overlap_counts_and_just_under_does_not():
    gt = [_box(1, "car", (0, 0, 10, 10))]
    # The prediction is contained. Intersection 50, union 100, IoU exactly 0.50.
    exact = [_box(1, "car", (0, 0, 10, 5), score=0.6)]
    under = [_box(1, "car", (0, 0, 10, 4.9), score=0.6)]
    assert count_detections(gt, exact)["tp"] == 1
    assert count_detections(gt, under)["tp"] == 0


def test_identity_assignment_is_global_and_a_miss_lowers_hota():
    gt = (
        [_box(frame, "car", (0, 0, 10, 10), track_id="a") for frame in range(1, 6)]
        + [_box(frame, "car", (20, 0, 30, 10), track_id="a") for frame in range(6, 9)]
        + [_box(frame, "car", (0, 0, 10, 10), track_id="b") for frame in range(9, 13)]
    )
    pred = (
        [_box(frame, "car", (0, 0, 10, 10), track_id="p1", score=0.9) for frame in range(1, 6)]
        + [_box(frame, "car", (20, 0, 30, 10), track_id="p2", score=0.9) for frame in range(6, 9)]
        + [_box(frame, "car", (0, 0, 10, 10), track_id="p1", score=0.9) for frame in range(9, 13)]
    )
    # Greedy identity assignment would keep the 5-frame pair and drop the 4-frame pair.
    # The maximum assignment keeps 3 + 4 = 7 identity true positives.
    scores = tracking_counts(gt, pred)
    assert scores["idf1"] == 14 / 24

    missed = [_box(frame, "car", (0, 0, 10, 10), track_id="g") for frame in (1, 2, 3)]
    partial = [
        _box(1, "car", (0, 0, 10, 10), track_id="p", score=0.9),
        _box(3, "car", (0, 0, 10, 10), track_id="p", score=0.9),
    ]
    partial_scores = tracking_counts(missed, partial)
    assert partial_scores["fragmentations"] == 1
    assert abs(partial_scores["ass_a"] - (2 / 3)) < 1e-9
    assert abs(partial_scores["hota"] - (2 / 3)) < 1e-9


def test_identity_true_positives_count_every_overlapping_pair():
    # p2 fits better in frame 2. CLEAR still keeps the continued pair, and the
    # identity assignment credits p1 with both frames.
    gt = [_box(frame, "car", (0, 0, 10, 10), track_id="g") for frame in (1, 2)]
    pred = [
        _box(1, "car", (0, 0, 10, 8), track_id="p1"),
        _box(2, "car", (0, 0, 10, 8), track_id="p1"),
        _box(2, "car", (0, 0, 10, 10), track_id="p2"),
    ]
    scores = tracking_counts(gt, pred)
    assert scores["id_tp"] == 2
    assert scores["idf1"] == 4 / 5
    assert scores["identity_switches"] == 0
    assert (scores["tp"], scores["fp"], scores["fn"]) == (2, 1, 0)


def test_a_switch_after_a_gap_is_counted():
    gt = [_box(frame, "car", (0, 0, 10, 10), track_id="g") for frame in (1, 2, 3)]
    pred = [
        _box(1, "car", (0, 0, 10, 10), track_id="a"),
        _box(3, "car", (0, 0, 10, 10), track_id="b"),
    ]
    scores = tracking_counts(gt, pred)
    assert scores["identity_switches"] == 1
    assert scores["fragmentations"] == 1


def test_hota_prefers_the_track_that_aligns_over_the_sequence():
    # In frame 3 a one-frame track overlaps slightly better than the track
    # that followed the object throughout. HOTA keeps the aligned track.
    gt = [_box(frame, "car", (0, 0, 10, 10), track_id="g") for frame in (1, 2, 3)]
    pred = [_box(frame, "car", (0, 0, 10, 9), track_id="long") for frame in (1, 2, 3)]
    pred.append(_box(3, "car", (0, 0, 10, 10), track_id="short"))
    scores = tracking_counts(gt, pred)
    assert scores["det_a"] == 3 / 4
    assert scores["ass_a"] == 1.0


def test_track_linking_keeps_an_identity_and_reports_a_gap():
    detections = [
        _box(1, "car", (0, 0, 10, 10)),
        _box(2, "car", (1, 0, 11, 10)),
        _box(4, "car", (1, 0, 11, 10)),
    ]
    linked = link_tracks(detections, iou_threshold=0.5)
    assert [item["track_id"] for item in linked] == [1, 1, 1]
    assert all(item["label_origin"] == "model_assisted_pending" for item in linked)
    assert any("no interpolation provenance" in issue for issue in track_structure_issues(linked))
    assert track_structure_issues([{"frame": 1, "track_id": ""}]) == ["frame 1: missing track id"]
