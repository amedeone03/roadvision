"""Manifest and annotation checks. No video and no CVAT server."""

import csv
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "validate_evaluation",
    ROOT / "evaluation" / "tools" / "validate_evaluation.py",
)
schema = importlib.util.module_from_spec(SPEC)
sys.modules["validate_evaluation"] = schema
SPEC.loader.exec_module(schema)

EXAMPLES = ROOT / "evaluation"


def test_checked_in_examples_are_valid():
    manifest = schema.validate_manifest(EXAMPLES / "dataset_manifest.example.csv")
    annotations = schema.validate_annotations(
        EXAMPLES / "annotations.example.csv",
        manifest,
    )

    assert {row["split"] for row in manifest} == {"train", "validation", "test"}
    assert len(annotations) == 5


def test_evaluation_interval_uses_source_indexes_and_the_same_seed():
    labels = schema.load_labels()
    full = schema.stratified_frame_indices(3601, seed=labels["sampling_seed"])
    same = schema.stratified_frame_indices(
        3601,
        seed=labels["sampling_seed"],
        interval=(1, 3601),
    )
    limited = schema.stratified_frame_indices(
        3601,
        seed=labels["sampling_seed"],
        interval=(1066, 3601),
        exclude=tuple(range(3001, 3091)),
    )

    assert full == same
    assert len(limited) == 60
    assert all(1066 <= frame <= 3601 for frame in limited)
    assert not set(limited) & set(range(3001, 3091))


def test_tracking_window_must_lie_inside_the_evaluation_interval(tmp_path):
    fields = schema.MANIFEST_FIELDS + ("evaluation_start_frame", "evaluation_end_frame")
    path = tmp_path / "outside.csv"
    _write_rows(path, fields, [
        _sequence(
            tracking_start_frame="10",
            tracking_end_frame="99",
            evaluation_start_frame="200",
            evaluation_end_frame="800",
        )
    ])

    try:
        schema.validate_manifest(path)
    except schema.EvaluationSchemaError as exc:
        assert any("evaluation interval" in message for message in exc.errors)
    else:
        raise AssertionError("a window outside the interval was accepted")


def test_sampler_is_stable_and_skips_excluded_frames():
    labels = schema.load_labels()
    first = schema.stratified_frame_indices(
        1800,
        seed=labels["sampling_seed"],
        bins=labels["sampling_bins"],
        per_bin=labels["sampling_per_bin"],
        exclude=tuple(range(100, 190)),
    )
    second = schema.stratified_frame_indices(
        1800,
        seed=labels["sampling_seed"],
        exclude=tuple(range(100, 190)),
    )

    assert first == second
    assert len(first) == 60
    assert all(1 <= frame <= 1800 for frame in first)
    assert not set(first) & set(range(100, 190))


def test_one_recording_group_cannot_cross_splits(tmp_path):
    path = _write_manifest(tmp_path, _sequence(video_id="rv-seq-02", split="train"))

    try:
        schema.validate_manifest(path)
    except schema.EvaluationSchemaError as exc:
        assert any("recording_group" in message for message in exc.errors)
    else:
        raise AssertionError("a split conflict was accepted")


def test_malformed_labels_name_the_field(tmp_path):
    manifest = schema.validate_manifest(EXAMPLES / "dataset_manifest.example.csv")
    broken = dict(manifest[1])
    rows = [
        _annotation(video_id="rv-seq-02", frame_index="100", lane_membership="UNKNOWN"),
        _annotation(
            video_id="rv-seq-02",
            frame_index="100",
            annotation_id="box-outside",
            x2="4000",
        ),
        _annotation(
            video_id="rv-seq-02",
            frame_index="120",
            annotation_id="missing-track",
            track_id="",
        ),
        _annotation(
            video_id="rv-seq-02",
            frame_index="40",
            annotation_id="pending-test",
            label_origin="model_assisted_pending",
            track_id="",
        ),
    ]
    path = tmp_path / "annotations.csv"
    _write_rows(path, schema.ANNOTATION_FIELDS, rows)

    try:
        schema.validate_annotations(path, [broken, manifest[1]])
    except schema.EvaluationSchemaError as exc:
        text = "\n".join(exc.errors)
    else:
        raise AssertionError("malformed annotations were accepted")

    assert "lane_membership" in text
    assert "outside" in text
    assert "track_id" in text
    assert "test annotations" in text


def test_missing_manifest_column_is_reported(tmp_path):
    path = tmp_path / "manifest.csv"
    path.write_text("video_id\nrv-seq-01\n", encoding="utf-8")

    try:
        schema.validate_manifest(path)
    except schema.EvaluationSchemaError as exc:
        assert "missing columns" in exc.errors[0]
        assert "split" in exc.errors[0]
    else:
        raise AssertionError("a headerless contract was accepted")


def _write_manifest(path, extra):
    base = list(csv.DictReader((EXAMPLES / "dataset_manifest.example.csv").open(encoding="utf-8")))
    destination = path / "manifest.csv"
    _write_rows(destination, schema.MANIFEST_FIELDS, base + [extra])
    return destination


def _write_rows(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _sequence(**overrides):
    row = {
        "dataset_version": "0.1.0",
        "video_id": "rv-seq-99",
        "recording_group": "group-urban-a",
        "split": "test",
        "source": "planned",
        "width": "1920",
        "height": "1080",
        "fps": "30",
        "frame_count": "1200",
        "sampling_seed": "20261122",
        "scene_tags": "urban-daylight",
        "detection_frame_target": "60",
        "tracking_start_frame": "0",
        "tracking_end_frame": "0",
    }
    row.update(overrides)
    return row


def _annotation(**overrides):
    row = {
        "dataset_version": "0.1.0",
        "video_id": "rv-seq-02",
        "frame_index": "40",
        "annotation_id": "bad-lane",
        "kind": "object",
        "class_name": "car",
        "x1": "10",
        "y1": "10",
        "x2": "40",
        "y2": "40",
        "occlusion": "none",
        "truncation": "none",
        "difficulty": "normal",
        "lane_membership": "IN_LANE",
        "approach_label": "",
        "track_id": "",
        "label_origin": "manual",
        "annotator_id": "ann-a",
        "adjudication_id": "",
    }
    row.update(overrides)
    return row
