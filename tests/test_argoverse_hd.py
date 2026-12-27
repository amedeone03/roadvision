"""Argoverse-HD scoring rules on made-up boxes. No dataset and no model."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

import argoverse_hd as hd  # noqa: E402

BOX = (100.0, 100.0, 200.0, 200.0)
CLASSES = ("person", "bicycle", "car", "motorcycle", "bus", "truck", "traffic_light", "stop_sign")


def _row(frame, track, name="car", box=BOX, ignored=False):
    return {"frame": frame, "track_id": str(track), "class_name": name, "box": box, "ignored": ignored}


def _labels_file(tmp_path, drives):
    """``drives`` maps a name to its frame count and its (frame, track, class, extra) labels."""

    images, annotations = [], []
    for sid, (frames, labels) in enumerate(drives.values()):
        first = len(images)
        images += [{"id": first + fid, "sid": sid, "fid": fid, "name": f"{fid}.jpg"} for fid in range(frames)]
        for frame, track, name, extra in labels:
            annotations.append({
                "image_id": first + frame, "category_id": CLASSES.index(name), "track": track,
                "bbox": [100, 100, 100, 100], "iscrowd": False, "ignore": False, **extra,
            })
    path = tmp_path / "val.json"
    path.write_text(json.dumps({
        "categories": [{"id": index, "name": name} for index, name in enumerate(CLASSES)],
        "sequences": list(drives), "images": images, "annotations": annotations,
    }))
    return path


def _results(tmp_path, labels, drives):
    """``drives`` maps a name to its frame count and its (frame, track, class) predictions."""

    results = tmp_path / "run"
    (results / "data").mkdir(parents=True)
    for name, (_frames, rows) in drives.items():
        with (results / "data" / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(hd.RESULT_FIELDS)
            writer.writerows((frame, track, kind, 0.9, *BOX) for frame, track, kind in rows)
    (results / "run.json").write_text(json.dumps({
        "labels_sha256": hd._sha256(labels),
        "drives": {name: frames for name, (frames, _rows) in drives.items()},
    }))
    return results


def test_labels_become_corner_boxes_and_unscored_classes_are_skipped(tmp_path):
    path = _labels_file(tmp_path, {"a": (2, [
        (1, 7, "car", {}), (1, 8, "stop_sign", {}), (0, 9, "person", {"iscrowd": True}),
    ])})
    drive = hd.read_labels(path)["a"]
    assert drive["images"] == ["0.jpg", "1.jpg"]
    assert drive["boxes"] == [_row(1, 7), _row(0, 9, "person", ignored=True)]


def test_a_track_labeled_twice_in_one_frame_is_refused(tmp_path):
    path = _labels_file(tmp_path, {"a": (1, [(0, 7, "car", {}), (0, 7, "car", {})])})
    with pytest.raises(hd.DatasetError, match="labeled twice"):
        hd.read_labels(path)


def test_the_vehicle_group_forgives_a_car_called_a_truck():
    labels, predictions = [_row(0, 1, "truck")], [_row(0, 5, "car")]
    assert [len(rows) for rows in hd.scorable_boxes(labels, predictions, "vehicle")] == [1, 1]
    assert hd.score_drive(labels, predictions, "vehicle", 0.0)["tp"] == 1
    assert hd.score_drive(labels, predictions, "truck", 0.0)["fn"] == 1
    assert hd.score_drive(labels, predictions, "car", 0.0)["fp"] == 1


def test_predictions_mostly_inside_an_ignored_region_are_dropped():
    region = _row(0, 1, box=(0.0, 0.0, 60.0, 100.0), ignored=True)
    inside, half = _row(0, 5, box=(0.0, 0.0, 100.0, 100.0)), _row(0, 6, box=(10.0, 0.0, 110.0, 100.0))
    targets, kept = hd.scorable_boxes([region], [inside, half], "car")
    assert targets == []
    assert [row["track_id"] for row in kept] == ["6"]
    # A crowd of people does not excuse a car.
    assert len(hd.scorable_boxes([{**region, "class_name": "person"}], [inside], "car")[1]) == 1


def test_the_height_rule_makes_small_labels_neutral():
    small, tall = (0.0, 0.0, 50.0, 25.0), (0.0, 0.0, 50.0, 26.0)
    assert [len(rows) for rows in hd.scorable_boxes([_row(0, 1, box=small)], [_row(0, 5, box=tall)], "car", 25.0)] == [0, 0]
    assert [len(rows) for rows in hd.scorable_boxes([_row(0, 1, box=tall)], [_row(0, 5, box=small)], "car", 25.0)] == [1, 1]
    assert [len(rows) for rows in hd.scorable_boxes([], [_row(0, 5, box=small), _row(0, 6, box=tall)], "car", 25.0)] == [0, 1]
    assert [len(rows) for rows in hd.scorable_boxes([_row(0, 1, box=small)], [], "car")] == [1, 0]


def test_found_objects_are_counted_by_label_height():
    small, tall = (0.0, 0.0, 50.0, 25.0), (300.0, 0.0, 500.0, 200.0)
    labels = [_row(0, 1, box=small), _row(0, 2, box=tall), _row(1, 2, box=tall)]
    bands = hd.found_by_height(labels, [_row(0, 5, box=tall)], "car")
    assert bands["up_to_25"] == {"labeled": 1, "found": 0}
    assert bands["over_100"] == {"labeled": 2, "found": 1}


def test_drives_pool_their_counts(tmp_path):
    labels = _labels_file(tmp_path, {
        "a": (4, [(frame, 1, "car", {}) for frame in range(4)]),
        "b": (2, [(frame, 1, "car", {}) for frame in range(2)]),
    })
    # Drive a is tracked in all four frames. Nothing is found in drive b.
    results = _results(tmp_path, labels, {"a": (4, [(frame, 9, "car") for frame in range(4)]), "b": (2, [])})
    assert hd.main(["score", "--labels", str(labels), "--results", str(results), "--workers", "1"]) == 0
    scores = json.loads((results / "scores.json").read_text())["scores"]["all"]
    car = scores["car"]["all_drives"]
    assert (car["tp"], car["fp"], car["fn"]) == (4, 0, 2)
    assert car["precision"] == 1.0
    assert car["recall"] == pytest.approx(4 / 6)
    assert car["mota"] == pytest.approx(4 / 6)
    assert car["idf1"] == pytest.approx(8 / 10)
    assert car["det_a"] == pytest.approx(4 / 6)
    assert car["ass_a"] == pytest.approx(1.0)
    assert car["hota"] == pytest.approx((4 / 6) ** 0.5)
    assert scores["person"]["all_drives"]["hota"] is None


def test_a_changed_label_file_or_unfinished_run_is_not_scored(tmp_path, capsys):
    labels = _labels_file(tmp_path, {"a": (1, [])})
    results = _results(tmp_path, labels, {"a": (1, [])})
    command = ["score", "--labels", str(labels), "--results", str(results), "--workers", "1"]
    assert hd.main(command) == 0
    labels.write_text(labels.read_text() + "\n")
    assert hd.main(command) == 1
    assert "different label file" in capsys.readouterr().err
    (results / "run.json").unlink()
    assert hd.main(command) == 1


def test_a_result_outside_the_drive_is_refused(tmp_path):
    labels = _labels_file(tmp_path, {"a": (1, [])})
    results = _results(tmp_path, labels, {"a": (1, [(3, 1, "car")])})
    with pytest.raises(hd.DatasetError, match="outside 0 to 0"):
        hd.score_results(labels, results)


@pytest.mark.parametrize(("requested", "expected"), [(None, 640), (1280, 1280)])
def test_the_image_size_override_reports_the_size_in_effect(requested, expected):
    detector = SimpleNamespace(_model=SimpleNamespace(overrides={"imgsz": 640}))
    assert hd.set_image_size(detector, requested) == expected
    assert detector._model.overrides["imgsz"] == expected
