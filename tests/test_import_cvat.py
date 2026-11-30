"""CVAT import checks. No server, video, or model."""

import csv
import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "evaluation" / "fixtures"


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


importer = _load("import_cvat", "evaluation/tools/import_cvat.py")
schema = _load("validate_evaluation", "evaluation/tools/validate_evaluation.py")

FIELDS = (
    "dataset_version,video_id,recording_group,split,source,width,height,fps,"
    "frame_count,sampling_seed,scene_tags,detection_frame_target,"
    "tracking_start_frame,tracking_end_frame"
).split(",")
EXTRACTION_FIELDS = (
    "video_id", "recording_group", "split", "role", "source_frame", "cvat_frame",
    "filename", "clip_filename", "width", "height", "fps", "source_sha256",
)


def test_detection_fixture_maps_source_frames_and_quarantines_bad_boxes(tmp_path):
    dataset, extraction = _tables(tmp_path)
    output, warnings = _paths(tmp_path, "detection")
    result = importer.import_cvat(
        FIXTURES / "detection_images.xml",
        extraction,
        dataset,
        output,
        warnings,
        task="detection",
        annotator_id="ann-a",
    )
    rows = _read(output)
    flagged = _read(warnings)
    schema.validate_annotations(output, schema.validate_manifest(dataset))

    assert result["annotations"] == 2
    assert {row["frame_index"] for row in rows} == {"10"}
    car = next(row for row in rows if row["kind"] == "object")
    assert car["class_name"] == "car"
    assert car["lane_membership"] == "IN_LANE"
    assert car["label_origin"] == "manual"
    assert car["track_id"] == ""
    assert car["x1"] == "10" and car["x2"] == "40"
    assert next(row["kind"] for row in rows if row["kind"] == "ignore_region") == "ignore_region"
    assert {row["reason"] for row in flagged} == {
        "unknown_class",
        "missing_lane",
        "box_outside",
        "mapping_conflict",
        "mapping_error",
    }
    assert len(rows) + len(flagged) == 7


def test_tracking_fixture_preserves_identity_and_pending_origins(tmp_path):
    dataset, extraction = _tables(tmp_path)
    output, warnings = _paths(tmp_path, "tracking")
    importer.import_cvat(
        FIXTURES / "tracking_video.xml",
        extraction,
        dataset,
        output,
        warnings,
        task="tracking",
        annotator_id="ann-a",
    )
    rows = _read(output)
    flagged = _read(warnings)
    schema.validate_annotations(output, schema.validate_manifest(dataset))

    kept = {(row["track_id"], row["frame_index"], row["label_origin"]) for row in rows}
    assert ("7", "200", "manual") in kept
    assert ("7", "201", "interpolated_pending") in kept
    assert ("11", "200", "model_assisted_pending") in kept
    assert all(row["frame_index"] != "202" for row in rows)
    assert {row["reason"] for row in flagged} == {
        "outside",
        "ambiguous_occlusion",
        "unknown_class",
        "mapping_error",
    }
    outside = next(row for row in flagged if row["reason"] == "outside")
    assert outside["source_frame"] == "202"
    assert outside["track_id"] == "7"
    assert len(rows) + len(flagged) == 7


def test_pending_boxes_on_a_test_split_are_quarantined(tmp_path):
    dataset, extraction = _tables(tmp_path, split="test")
    export = tmp_path / "pending.xml"
    export.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <track id="3" label="car" source="manual">
    <box frame="0" keyframe="1" outside="0" occluded="0" xtl="1" ytl="1" xbr="8" ybr="8">
      <attribute name="lane_membership">IN_LANE</attribute>
      <attribute name="truncation">none</attribute>
      <attribute name="difficulty">normal</attribute>
    </box>
    <box frame="1" keyframe="0" outside="0" occluded="0" xtl="2" ytl="1" xbr="9" ybr="8">
      <attribute name="lane_membership">IN_LANE</attribute>
      <attribute name="occlusion">none</attribute>
      <attribute name="truncation">none</attribute>
      <attribute name="difficulty">normal</attribute>
    </box>
  </track>
</annotations>
""",
        encoding="utf-8",
    )
    output, warnings = _paths(tmp_path, "test-split")
    importer.import_cvat(
        export, extraction, dataset, output, warnings,
        task="tracking", annotator_id="ann-b",
    )
    rows = _read(output)
    flagged = _read(warnings)

    assert [row["label_origin"] for row in rows] == ["manual"]
    assert flagged[0]["reason"] == "pending_on_test"
    assert flagged[0]["source_frame"] == "201"
    schema.validate_annotations(output, schema.validate_manifest(dataset))


def test_invalid_exports_fail_clearly(tmp_path):
    dataset, extraction = _tables(tmp_path)
    broken = tmp_path / "broken.xml"
    broken.write_text("<annotations>", encoding="utf-8")
    output, warnings = _paths(tmp_path, "broken")

    try:
        importer.import_cvat(
            broken, extraction, dataset, output, warnings,
            task="detection", annotator_id="ann-a",
        )
    except importer.ImportCvatError as exc:
        assert "not valid XML" in str(exc)
    else:
        raise AssertionError("broken XML was accepted")

    assert not output.exists()


def _tables(directory, *, split="historical"):
    dataset = directory / "dataset.csv"
    extraction = directory / "extraction.csv"
    with dataset.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerow({
            "dataset_version": "0.1.0",
            "video_id": "rv-synth-01",
            "recording_group": "group-synth",
            "split": split,
            "source": "historical" if split == "historical" else "owned",
            "width": "100",
            "height": "100",
            "fps": "10",
            "frame_count": "400",
            "sampling_seed": "20261122",
            "scene_tags": "synthetic",
            "detection_frame_target": "60",
            "tracking_start_frame": "200",
            "tracking_end_frame": "289",
        })
    rows = [
        _extraction("detection", 10, 0, "detection_frames/rv-synth-01_source_000010.png"),
        _extraction("detection", 40, 1, "detection_frames/rv-synth-01_source_000040.png"),
        _extraction("tracking", 200, 0, "tracking/frames/rv-synth-01_source_000200.png"),
        _extraction("tracking", 201, 1, "tracking/frames/rv-synth-01_source_000201.png"),
        _extraction("tracking", 202, 2, "tracking/frames/rv-synth-01_source_000202.png"),
    ]
    for row in rows:
        row["split"] = split
    with extraction.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXTRACTION_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return dataset, extraction


def _extraction(role, source_frame, cvat_frame, filename):
    return {
        "video_id": "rv-synth-01",
        "recording_group": "group-synth",
        "split": "historical",
        "role": role,
        "source_frame": str(source_frame),
        "cvat_frame": str(cvat_frame),
        "filename": filename,
        "clip_filename": "",
        "width": "100",
        "height": "100",
        "fps": "10.000000",
        "source_sha256": "abc",
    }


def _paths(directory, name):
    return directory / f"{name}.csv", directory / f"{name}-warnings.csv"


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
