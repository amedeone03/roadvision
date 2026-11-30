"""Freeze-record checks. They do not run RoadVision or require a download."""

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


freeze = _load("freeze_dataset", "evaluation/tools/freeze_dataset.py")
schema = _load("validate_evaluation_for_freeze_test", "evaluation/tools/validate_evaluation.py")


def _record():
    path = ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_frozen_record_matches_the_manifest_sampler_and_task_tables():
    record = _record()
    manifest = schema.validate_manifest(ROOT / "evaluation" / "independent_manifest.csv")
    labels = schema.load_labels()
    by_id = {row["video_id"]: row for row in manifest}

    assert freeze.structural_errors(record) == []
    assert record["workloads"] == {
        "detection_frames": 360,
        "tracking_windows": 4,
        "tracking_frames": 360,
    }
    text = (ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json").read_text(encoding="utf-8")
    assert "/Users/" not in text
    for item in record["sequences"]:
        row = by_id[item["video_id"]]
        assert item["split"] == row["split"]
        assert item["recording_group"] == row["recording_group"]
        assert item["sampling_seed"] == 20261122
        interval = schema.evaluation_interval(row)
        start = int(row["tracking_start_frame"])
        exclude = () if start == 0 else tuple(range(start, int(row["tracking_end_frame"]) + 1))
        expected = schema.stratified_frame_indices(
            int(row["frame_count"]),
            seed=20261122,
            bins=int(labels["sampling_bins"]),
            per_bin=int(labels["sampling_per_bin"]),
            exclude=exclude,
            interval=interval,
        )
        assert item["detection_source_frames"] == expected
        assert item["source_sha256"]
    fingerprints = record["integrity"]
    assert fingerprints["independent_manifest_sha256"] == freeze.file_sha256(
        ROOT / "evaluation" / "independent_manifest.csv"
    )
    assert fingerprints["acquisition_catalog_sha256"] == freeze.file_sha256(
        ROOT / "evaluation" / "acquisition_catalog.csv"
    )
    assert fingerprints["labels_schema_sha256"] == freeze.file_sha256(
        ROOT / "evaluation" / "schemas" / "labels.json"
    )
    assert freeze._task_errors(ROOT, record) == []


def test_freeze_rejects_a_moved_group_and_a_machine_path():
    record = _record()
    moved = json.loads(json.dumps(record))
    moved["sequences"][0]["split"] = "train"
    moved["sequences"][4]["recording_group"] = moved["sequences"][0]["recording_group"]
    errors = freeze.structural_errors(moved)
    assert any("recording_group" in error for error in errors)

    leaked = json.loads(json.dumps(record))
    leaked["sequences"][0]["source_path"] = "/Users/example/private.hevc"
    assert any("portable" in error or "machine path" in error for error in freeze.structural_errors(leaked))

    overlapped = json.loads(json.dumps(record))
    window_start = overlapped["sequences"][1]["tracking_start_frame"]
    overlapped["sequences"][1]["detection_source_frames"][0] = window_start
    assert any("overlap" in error for error in freeze.structural_errors(overlapped))
