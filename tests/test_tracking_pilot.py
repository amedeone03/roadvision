"""Tracking-pilot preparation and import checks.

These tests use synthetic PNGs and CVAT XML. They do not call CVAT,
read a dashcam recording, or load a model.
"""

import csv
import importlib.util
import json
import struct
import sys
import zlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


importer = _load("import_cvat_tracking", "evaluation/tools/import_cvat.py")
pilot = _load("prepare_tracking_pilot", "evaluation/tools/prepare_tracking_pilot.py")
report = _load("report_tracking_qc", "evaluation/tools/report_tracking_qc.py")

FIELDS = (
    "dataset_version,video_id,recording_group,split,source,width,height,fps,"
    "frame_count,sampling_seed,scene_tags,detection_frame_target,"
    "tracking_start_frame,tracking_end_frame"
).split(",")
EXTRACTION_FIELDS = (
    "video_id", "recording_group", "split", "role", "source_frame", "cvat_frame",
    "filename", "clip_filename", "width", "height", "fps", "source_sha256",
)


def test_prefix_copy_keeps_bytes_and_source_mapping(tmp_path):
    sequence = _sequence(tmp_path, start=200, length=25)
    output = tmp_path / "tracking_pilot"
    result = pilot.prepare_tracking_pilot(sequence, output, count=20)

    assert result["cvat_frame_start"] == 0
    assert result["cvat_frame_end"] == 19
    assert result["source_frame_start"] == 200
    assert result["source_frame_end"] == 219
    rows = _read(output / "frame_map.csv")
    assert [int(row["cvat_frame"]) for row in rows] == list(range(20))
    assert [int(row["source_frame"]) for row in rows] == list(range(200, 220))
    assert rows[0]["video_id"] == "rv-synth-01"
    assert rows[0]["width"] == "32" and rows[0]["height"] == "16"
    assert rows[0]["source_sha256"]
    original = sequence / "tracking/frames/rv-synth-01_source_000200.png"
    copied = output / "frames" / original.name
    assert copied.read_bytes() == original.read_bytes()
    assert len(list((output / "frames").iterdir())) == 20


def test_mapping_follows_the_manifest_instead_of_a_fixed_offset(tmp_path):
    sequence = _sequence(tmp_path / "other", start=50, length=20, video_id="rv-offset-01")
    output = tmp_path / "offset-pilot"
    result = pilot.prepare_tracking_pilot(sequence, output, count=20)
    assert result["source_frame_start"] == 50
    assert result["cvat_frame_start"] == 0
    assert int(_read(output / "frame_map.csv")[-1]["source_frame"]) == 69


def test_a_range_that_does_not_start_at_cvat_zero_is_refused(tmp_path):
    sequence = _sequence(tmp_path, start=200, length=20, cvat_offset=10)
    try:
        pilot.prepare_tracking_pilot(sequence, tmp_path / "bad", count=20)
    except pilot.TrackingPilotError as exc:
        assert "CVAT frame 10" in str(exc)
    else:
        raise AssertionError("a non-zero CVAT prefix was prepared")
    assert not (tmp_path / "bad").exists()


def test_twenty_frame_and_full_window_maps_stay_compatible(tmp_path):
    dataset, short_map = _dataset(tmp_path / "short", start=200, end=219, frames=range(200, 220))
    _import_box(tmp_path / "short", dataset, short_map, frame=19, track="4")
    short_rows = _read(tmp_path / "short" / "annotations.csv")
    assert short_rows[0]["frame_index"] == "219"
    assert short_rows[0]["track_id"] == "4"

    dataset, full_map = _dataset(tmp_path / "full", start=200, end=289, frames=range(200, 290))
    _import_box(tmp_path / "full", dataset, full_map, frame=0, track="1")
    _import_box(tmp_path / "full", dataset, full_map, frame=89, track="1", name="end")
    assert _read(tmp_path / "full" / "annotations.csv")[0]["frame_index"] == "200"
    assert _read(tmp_path / "full" / "end.csv")[0]["frame_index"] == "289"

    dataset, offset_map = _dataset(tmp_path / "offset", start=50, end=69, frames=range(50, 70), video_id="rv-offset-01")
    _import_box(tmp_path / "offset", dataset, offset_map, frame=0, track="2")
    assert _read(tmp_path / "offset" / "annotations.csv")[0]["frame_index"] == "50"


def test_track_identity_start_end_interpolation_and_occlusion(tmp_path):
    dataset, extraction = _dataset(tmp_path, start=200, end=204, frames=range(200, 205))
    export = tmp_path / "tracks.xml"
    export.write_text(
        _xml(
            _track("7", "car", [
                _box(0),
                _box(1, keyframe="0", xtl=3),
                _box(2, outside="1"),
            ]),
            _track("8", "truck", [
                _box(0, occluded="0", occlusion="partial", xtl=20, xbr=40, ybr=30),
            ]),
            _track("9", "car", [
                _box(0, occluded="1", occlusion="heavy", xtl=50, xbr=70, ybr=30),
            ]),
        ),
        encoding="utf-8",
    )
    output, warnings = tmp_path / "annotations.csv", tmp_path / "warnings.csv"
    importer.import_cvat(
        export, extraction, dataset, output, warnings,
        task="tracking", annotator_id="ann-a",
    )
    rows = _read(output)
    flagged = _read(warnings)
    kept = {(row["track_id"], row["frame_index"], row["label_origin"], row["occlusion"]) for row in rows}
    assert ("7", "200", "manual", "none") in kept
    assert ("7", "201", "interpolated_pending", "none") in kept
    assert ("9", "200", "manual", "heavy") in kept
    assert all(row["frame_index"] != "202" for row in rows)
    assert all(row["track_id"] != "8" for row in rows)
    outside = next(row for row in flagged if row["reason"] == "outside")
    assert outside["track_id"] == "7" and outside["source_frame"] == "202"
    assert any(row["reason"] == "ambiguous_occlusion" and row["track_id"] == "8" for row in flagged)


def test_missing_fields_invalid_boxes_and_repeated_track_ids(tmp_path):
    dataset, extraction = _dataset(tmp_path, start=200, end=202, frames=range(200, 203))
    export = tmp_path / "bad.xml"
    export.write_text(
        _xml(
            _track("3", "car", [_box(0, truncation="")]),
            _track("4", "car", [_box(0, xtl="bad")]),
            _track("5", "bus", [_box(1, xtl=90, xbr=120)]),
            _track("6", "car", [_box(0, xtl=10, xbr=20), _box(0, xtl=30, xbr=40)]),
            _track("6", "truck", [_box(1, xtl=10, xbr=20)]),
        ),
        encoding="utf-8",
    )
    output, warnings = tmp_path / "annotations.csv", tmp_path / "warnings.csv"
    importer.import_cvat(
        export, extraction, dataset, output, warnings,
        task="tracking", annotator_id="ann-a",
    )
    reasons = {row["reason"] for row in _read(warnings)}
    assert {"missing_attribute", "invalid_box", "box_outside", "duplicate_track"} <= reasons
    accepted = _read(output)
    assert all(row["track_id"] != "6" or row["frame_index"] != "201" for row in accepted)
    assert not any(row["track_id"] == "6" and row["class_name"] == "truck" for row in accepted)


def test_missing_human_export_does_not_create_labels(tmp_path):
    missing = tmp_path / "export" / "annotations.xml"
    written = report.report_tracking_qc(tmp_path / "qc_report.md", export_path=missing)
    text = (tmp_path / "qc_report.md").read_text(encoding="utf-8")
    assert written["status"] == "human_annotation_required"
    assert written["accepted_boxes"] == 0
    assert "Human annotation remains necessary" in text
    assert not (tmp_path / "annotations.csv").exists()


def test_tracking_video_matches_frame_map_order_and_pixels(tmp_path):
    sequence = _sequence(tmp_path / "sequence", start=200, length=20)
    prepared = tmp_path / "tracking_pilot"
    pilot.prepare_tracking_pilot(sequence, prepared, count=20)
    originals = {
        path: path.read_bytes()
        for path in (prepared / "frames").glob("*.png")
    }
    try:
        result = pilot.write_tracking_video(prepared)
    except pilot.TrackingPilotError as exc:
        if "ffmpeg is required" in str(exc):
            import pytest
            pytest.skip(str(exc))
        raise
    assert result["frames"] == 20
    assert result["codec"] == "libx264rgb"
    assert result["fps"] == "30000/1001"
    assert result["width"] == 32 and result["height"] == 16
    assert result["cvat_frame_start"] == 0 and result["cvat_frame_end"] == 19
    assert result["source_frame_start"] == 200 and result["source_frame_end"] == 219
    assert result["max_abs_diff"] == 0
    assert result["changed_pixels"] == 0
    assert abs(result["decoded_fps"] - (30000 / 1001)) < 1e-6
    assert Path(result["path"]).name == "roadvision_tracking_pilot.mp4"
    for path, payload in originals.items():
        assert path.read_bytes() == payload


def test_quality_report_separates_structure_from_annotation_concerns(tmp_path):
    dataset, extraction = _dataset(tmp_path, start=200, end=203, frames=range(200, 204))
    export = tmp_path / "quality.xml"
    export.write_text(
        _xml(
            _track("7", "car", [_box(0), _box(2, xtl=4)]),
            _track("8", "car", [_box(3, xtl=12, xbr=24)]),
        ),
        encoding="utf-8",
    )
    output, warnings = tmp_path / "annotations.csv", tmp_path / "warnings.csv"
    importer.import_cvat(
        export, extraction, dataset, output, warnings,
        task="tracking", annotator_id="ann-a",
    )
    mapping = tmp_path / "frame_map.csv"
    with mapping.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("cvat_frame", "source_frame", "width", "height"),
            lineterminator="\n",
        )
        writer.writeheader()
        for source in range(200, 204):
            writer.writerow({
                "cvat_frame": str(source - 200),
                "source_frame": str(source),
                "width": "100",
                "height": "80",
            })
    qc = report.report_tracking_qc(
        tmp_path / "qc.md",
        export_path=export,
        annotations_path=output,
        warnings_path=warnings,
        mapping_path=mapping,
    )
    assert qc["accepted_boxes"] == 3
    assert qc["unique_tracks"] == 2
    assert qc["structural_errors"] == []
    kinds = {item["kind"] for item in qc["quality_concerns"]}
    assert "identity_gap" in kinds
    assert "possible_fragmentation" in kinds


def _sequence(root, *, start, length, video_id="rv-synth-01", cvat_offset=0):
    root.mkdir(parents=True, exist_ok=True)
    frames = root / "tracking" / "frames"
    frames.mkdir(parents=True)
    rows = []
    for offset in range(length):
        source = start + offset
        name = f"{video_id}_source_{source:06d}.png"
        _write_png(frames / name, 32, 16)
        rows.append({
            "video_id": video_id,
            "recording_group": "group-synth",
            "split": "historical",
            "role": "tracking",
            "source_frame": str(source),
            "cvat_frame": str(offset + cvat_offset),
            "filename": f"tracking/frames/{name}",
            "clip_filename": "",
            "width": "32",
            "height": "16",
            "fps": "10",
            "source_sha256": "synthetic-checksum",
        })
    with (root / "extraction_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXTRACTION_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (root / "source_metadata.json").write_text(json.dumps({
        "video_id": video_id,
        "source_sha256": "synthetic-checksum",
    }), encoding="utf-8")
    return root


def _dataset(root, *, start, end, frames, video_id="rv-synth-01"):
    root.mkdir(parents=True, exist_ok=True)
    dataset = root / "dataset.csv"
    extraction = root / "extraction.csv"
    with dataset.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerow({
            "dataset_version": "0.1.0",
            "video_id": video_id,
            "recording_group": f"group-{video_id}",
            "split": "historical",
            "source": "historical",
            "width": "100",
            "height": "80",
            "fps": "10",
            "frame_count": "400",
            "sampling_seed": "20261122",
            "scene_tags": "synthetic",
            "detection_frame_target": "60",
            "tracking_start_frame": str(start),
            "tracking_end_frame": str(end),
        })
    with extraction.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXTRACTION_FIELDS, lineterminator="\n")
        writer.writeheader()
        for source in frames:
            writer.writerow({
                "video_id": video_id,
                "recording_group": f"group-{video_id}",
                "split": "historical",
                "role": "tracking",
                "source_frame": str(source),
                "cvat_frame": str(source - start),
                "filename": f"tracking/frames/{video_id}_source_{source:06d}.png",
                "clip_filename": "",
                "width": "100",
                "height": "80",
                "fps": "10",
                "source_sha256": "abc",
            })
    return dataset, extraction


def _import_box(root, dataset, extraction, *, frame, track, name="annotations"):
    export = root / f"{name}.xml"
    export.write_text(_xml(_track(track, "car", [_box(frame)])), encoding="utf-8")
    importer.import_cvat(
        export, extraction, dataset,
        root / f"{name}.csv", root / f"{name}-warnings.csv",
        task="tracking", annotator_id="ann-a",
    )


def _xml(*tracks):
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n<annotations>\n'
        "  <version>1.1</version>\n"
        + "\n".join(tracks)
        + "\n</annotations>\n"
    )


def _track(track_id, label, boxes):
    return f'  <track id="{track_id}" label="{label}" source="manual">\n' + "\n".join(boxes) + "\n  </track>"


def _box(frame, *, keyframe="1", outside="0", occluded="0", occlusion="none", lane="IN_LANE", truncation="none", difficulty="normal", xtl=1, ytl=1, xbr=8, ybr=8):
    occlusion_attribute = ""
    if occlusion is not None:
        occlusion_attribute = f'\n      <attribute name="occlusion">{occlusion}</attribute>'
    truncation_attribute = ""
    if truncation is not None:
        truncation_attribute = f'\n      <attribute name="truncation">{truncation}</attribute>'
    return (
        f'    <box frame="{frame}" keyframe="{keyframe}" outside="{outside}" '
        f'occluded="{occluded}" xtl="{xtl}" ytl="{ytl}" xbr="{xbr}" ybr="{ybr}">\n'
        f'      <attribute name="lane_membership">{lane}</attribute>'
        f"{occlusion_attribute}{truncation_attribute}\n"
        f'      <attribute name="difficulty">{difficulty}</attribute>\n'
        "    </box>"
    )


def _write_png(path, width, height):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"".join(b"\x00" + bytes(width * 3) for _ in range(height))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _read(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))
