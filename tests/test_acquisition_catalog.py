"""Acquisition catalog checks without a network call or a model."""

import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


catalog = _load("acquisition_catalog", "evaluation/tools/acquisition_catalog.py")
schema = _load("validate_evaluation_for_catalog", "evaluation/tools/validate_evaluation.py")


def test_phase_14_catalog_keeps_groups_and_verified_files_apart():
    rows = catalog.load_catalog(ROOT / "evaluation" / "acquisition_catalog.csv")
    manifest = schema.validate_manifest(ROOT / "evaluation" / "independent_manifest.csv")
    acquired = [row for row in rows if row["acquisition_status"] == "acquired"]
    splits = {}
    for row in rows:
        splits.setdefault(row["proposed_split"], set()).add(row["recording_group"])

    by_id = {row["video_id"]: row for row in manifest}
    assert len(rows) == 6
    assert [row["proposed_video_id"] for row in acquired] == [
        "rv-seq-01", "rv-seq-02", "rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06",
    ]
    assert set(by_id) == {"rv-seq-01", "rv-seq-02", "rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06"}
    assert by_id["rv-seq-01"]["split"] == "test"
    assert by_id["rv-seq-02"]["split"] == "test"
    assert by_id["rv-seq-03"]["split"] == "validation"
    assert by_id["rv-seq-04"]["split"] == "validation"
    assert by_id["rv-seq-05"]["split"] == "train"
    assert by_id["rv-seq-06"]["split"] == "train"
    assert by_id["rv-seq-01"]["recording_group"] != by_id["rv-seq-05"]["recording_group"]
    assert by_id["rv-seq-03"]["recording_group"] != by_id["rv-seq-04"]["recording_group"]
    assert by_id["rv-seq-05"]["recording_group"] != by_id["rv-seq-06"]["recording_group"]
    assert len({row["recording_group"] for row in manifest}) == 6
    assert by_id["rv-seq-02"]["recording_group"] not in {
        by_id["rv-seq-01"]["recording_group"],
        by_id["rv-seq-05"]["recording_group"],
    }
    assert by_id["rv-seq-01"]["tracking_start_frame"] == "0"
    assert by_id["rv-seq-01"]["tracking_end_frame"] == "0"
    assert by_id["rv-seq-04"]["tracking_start_frame"] == "0"
    assert by_id["rv-seq-04"]["tracking_end_frame"] == "0"
    assert int(by_id["rv-seq-02"]["tracking_end_frame"]) - int(by_id["rv-seq-02"]["tracking_start_frame"]) + 1 == 90
    assert by_id["rv-seq-02"]["evaluation_start_frame"] == "1066"
    assert by_id["rv-seq-02"]["evaluation_end_frame"] == "3601"
    assert by_id["rv-seq-03"]["evaluation_start_frame"] == "20"
    assert int(by_id["rv-seq-03"]["tracking_end_frame"]) - int(by_id["rv-seq-03"]["tracking_start_frame"]) + 1 == 90
    assert int(by_id["rv-seq-06"]["tracking_end_frame"]) - int(by_id["rv-seq-06"]["tracking_start_frame"]) + 1 == 90
    assert by_id["rv-seq-05"]["source"] == "public"
    assert {row["sampling_seed"] for row in manifest} == {"20261122"}
    assert int(by_id["rv-seq-05"]["tracking_end_frame"]) - int(by_id["rv-seq-05"]["tracking_start_frame"]) + 1 == 90
    assert "rv-historical-01" not in {row["proposed_video_id"] for row in rows}
    assert {len(groups) for groups in splits.values()} == {2}
    assert catalog.present_file_errors(rows, ROOT) == []


def test_acquired_row_requires_a_measurement_and_one_split_per_group(tmp_path):
    path = tmp_path / "catalog.csv"
    _write(path, [
        _row(acquisition_status="acquired", sha256="unknown"),
        _row(
            candidate_id="second",
            proposed_video_id="rv-seq-06",
            recording_group="group-synth",
            proposed_split="validation",
        ),
    ])

    try:
        catalog.load_catalog(path)
    except catalog.CatalogError as exc:
        message = str(exc)
    else:
        raise AssertionError("the catalog was accepted")

    assert "sha256" in message
    assert "recording_group" in message


def _write(path, rows):
    import csv

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=catalog.CATALOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _row(**overrides):
    row = {name: "unknown" for name in catalog.CATALOG_FIELDS}
    row.update({
        "candidate_id": "one",
        "proposed_video_id": "rv-seq-05",
        "proposed_split": "train",
        "recording_group": "group-synth",
        "dataset": "example",
        "sequence_id": "segment",
        "source_url": "https://example.test/video",
        "license_name": "MIT",
        "license_url": "https://example.test/license",
        "redistribution": "allowed",
        "access": "public_direct",
        "acquisition_status": "manual_required",
        "sha256": "unknown",
        "local_path": "",
        "notes": "test",
    })
    row.update(overrides)
    return row
