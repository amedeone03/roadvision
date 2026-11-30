"""Synthetic CVAT export through schema validation and scoring.

The frames are invented. Nothing here reads a recording or a model.
"""

import csv
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation" / "tools"))

from development_subset import select_development_subset  # noqa: E402
from score_evaluation import ScoreRefusal, load_predictions, score_tables  # noqa: E402


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


importer = _load("import_cvat_integration", "evaluation/tools/import_cvat.py")
schema = _load("validate_evaluation_integration", "evaluation/tools/validate_evaluation.py")


def _box(label, points, **attributes):
    xtl, ytl, xbr, ybr = points
    source = attributes.pop("source", "manual")
    body = "".join(f'<attribute name="{name}">{value}</attribute>' for name, value in attributes.items())
    return (
        f'<box label="{label}" source="{source}" occluded="0" '
        f'xtl="{xtl}" ytl="{ytl}" xbr="{xbr}" ybr="{ybr}">{body}</box>'
    )


def _build(tmp_path, *, split="train"):
    dataset = tmp_path / "dataset.csv"
    extraction = tmp_path / "extraction.csv"
    manifest_fields = (
        "dataset_version,video_id,recording_group,split,source,width,height,fps,"
        "frame_count,sampling_seed,scene_tags,detection_frame_target,"
        "tracking_start_frame,tracking_end_frame"
    ).split(",")
    with dataset.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=manifest_fields, lineterminator="\n")
        writer.writeheader()
        writer.writerow({
            "dataset_version": "0.1.0",
            "video_id": "rv-synth-01",
            "recording_group": "group-synth",
            "split": split,
            "source": "public",
            "width": "100",
            "height": "100",
            "fps": "10",
            "frame_count": "400",
            "sampling_seed": "20261122",
            "scene_tags": "synthetic",
            "detection_frame_target": "60",
            "tracking_start_frame": "10",
            "tracking_end_frame": "13",
        })
    extraction_fields = (
        "video_id", "recording_group", "split", "role", "source_frame", "cvat_frame",
        "filename", "clip_filename", "width", "height", "fps", "source_sha256",
    )
    with extraction.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=extraction_fields, lineterminator="\n")
        writer.writeheader()
        for source_frame, cvat_frame in ((10, 0), (11, 1), (12, 2), (13, 3)):
            writer.writerow({
                "video_id": "rv-synth-01",
                "recording_group": "group-synth",
                "split": split,
                "role": "detection",
                "source_frame": str(source_frame),
                "cvat_frame": str(cvat_frame),
                "filename": f"rv-synth-01_source_{source_frame:06d}.png",
                "clip_filename": "",
                "width": "100",
                "height": "100",
                "fps": "10",
                "source_sha256": "abc",
            })
    common = {
        "occlusion": "none",
        "truncation": "none",
        "difficulty": "normal",
        "track_id": "g",
    }
    export = tmp_path / "annotations.xml"
    export.write_text(
        f"""<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <version>1.1</version>
  <image id="0" name="rv-synth-01_source_000010.png" width="100" height="100">
    {_box("car", (10, 10, 40, 40), lane_membership="IN_LANE", **common)}
    {_box("ignore", (50, 50, 80, 80), source="manual")}
  </image>
  <image id="1" name="rv-synth-01_source_000011.png" width="100" height="100">
    {_box("car", (10, 10, 40, 40), lane_membership="OUT_LANE", **common)}
  </image>
  <image id="2" name="rv-synth-01_source_000012.png" width="100" height="100">
    {_box("car", (10, 10, 40, 40), lane_membership="IN_LANE", source="auto", **common)}
  </image>
  <image id="3" name="rv-synth-01_source_000013.png" width="100" height="100"/>
</annotations>
""",
        encoding="utf-8",
    )
    output = tmp_path / "annotations.csv"
    warnings = tmp_path / "warnings.csv"
    importer.import_cvat(
        export, extraction, dataset, output, warnings,
        task="detection", annotator_id="ann-a",
    )
    manifest = schema.validate_manifest(dataset)
    annotations = schema.validate_annotations(output, manifest)
    return manifest, annotations, output, warnings


def _predictions(tmp_path):
    path = tmp_path / "observations.csv"
    columns = (
        "frame,timestamp,track_id,class_id,class_name,confidence,x1,y1,x2,y2,"
        "contact_x,contact_y,lane_status,lane_reason,baseline_status,baseline_reason,"
        "normalized_lateral_margin,lane_valid,lane_geometry_valid,lane_temporal_reason,"
        "height,time_seconds,growth_robust_5,approach_state,tau_proxy_s,evidence,event_state"
    ).split(",")
    rows = [
        ("10", "1", "car", "0.9000", "10", "10", "40", "40", "IN_LANE"),
        ("10", "8", "truck", "0.4000", "50", "50", "80", "80", "UNKNOWN"),
        ("10", "4", "car", "0.1000", "70", "70", "90", "90", "OUT_LANE"),
        ("11", "1", "car", "0.8000", "10", "10", "40", "40", "UNKNOWN"),
        ("12", "3", "car", "0.9900", "10", "10", "40", "40", "IN_LANE"),
        ("13", "9", "car", "0.7000", "10", "10", "30", "30", "IN_LANE"),
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for frame, track, class_name, score, x1, y1, x2, y2, lane in rows:
            writer.writerow({
                "frame": frame, "timestamp": "0", "track_id": track, "class_id": "2",
                "class_name": class_name, "confidence": score, "x1": x1, "y1": y1,
                "x2": x2, "y2": y2, "contact_x": "0", "contact_y": "0",
                "lane_status": lane, "lane_reason": "", "baseline_status": "UNKNOWN",
                "baseline_reason": "", "normalized_lateral_margin": "", "lane_valid": "false",
                "lane_geometry_valid": "false", "lane_temporal_reason": "", "height": "0",
                "time_seconds": "0", "growth_robust_5": "", "approach_state": "UNKNOWN",
                "tau_proxy_s": "", "evidence": "", "event_state": "NONE",
            })
    return load_predictions(path)


def _approvals(*frames, adjudicator="ann-b"):
    return [
        {
            "video_id": "rv-synth-01",
            "frame_index": str(frame),
            "exhaustive": "true",
            "approved": "true",
            "adjudicator_id": adjudicator,
        }
        for frame in frames
    ]


def test_verified_frames_score_and_pending_frames_do_not(tmp_path):
    manifest, annotations, _output, warnings = _build(tmp_path)
    origins = {int(row["frame_index"]): row["label_origin"] for row in annotations if row["kind"] == "object"}
    assert origins[10] == "manual"
    assert origins[12] == "model_assisted_pending"
    assert list(csv.DictReader(warnings.open())) == []
    report = score_tables(manifest, annotations, _predictions(tmp_path), _approvals(10, 11, 13))
    detection = report["verified_development"]["metrics"]["detection"]
    assert detection["tp"] == 2
    assert detection["fp"] == 1
    assert detection["fn"] == 0
    assert detection["precision"] == 2 / 3
    assert detection["recall"] == 1
    assert detection["ap50"]["car"] == 1
    assert detection["map50_95"] == 1
    tracking = report["verified_development"]["metrics"]["tracking"]
    assert tracking["idf1"] == 0.8
    assert abs(tracking["hota"] - (2 / 3) ** 0.5) < 1e-9
    lane = report["verified_development"]["metrics"]["lane"]
    assert lane["strict_accuracy"] == 0.5
    assert lane["definite_coverage"] == 0.5
    assert lane["selective_accuracy"] == 1
    assert report["proxy_diagnostics"]["metrics"] is None
    assert report["held_out_test"]["status"] == "not run"
    assert report["structural"]["ineligible_annotations"] == 1


def test_an_approved_model_assisted_box_cannot_be_scored(tmp_path):
    manifest, annotations, _output, _warnings = _build(tmp_path)
    try:
        score_tables(manifest, annotations, _predictions(tmp_path), _approvals(10, 12))
    except ScoreRefusal as exc:
        assert "model_assisted_pending" in str(exc)
    else:
        raise AssertionError("model-assisted ground truth was scored")


def test_a_test_recording_is_refused(tmp_path):
    manifest, annotations, _output, _warnings = _build(tmp_path, split="test")
    try:
        score_tables(manifest, annotations, _predictions(tmp_path), _approvals(10))
    except ScoreRefusal as exc:
        assert "test recording" in str(exc)
    else:
        raise AssertionError("a test frame was scored")


def test_no_approval_leaves_the_verified_metrics_empty(tmp_path):
    manifest, annotations, _output, _warnings = _build(tmp_path)
    report = score_tables(manifest, annotations, _predictions(tmp_path), [])
    assert report["verified_development"]["status"] == "not eligible"
    assert report["verified_development"]["metrics"] is None


def test_development_subset_is_deterministic_and_excludes_test():
    frames = list(csv.DictReader((ROOT / "evaluation" / "annotation_task_frames.csv").open()))
    sequences = json.loads((ROOT / "evaluation" / "freeze" / "independent_dataset_freeze.json").read_text())["sequences"]
    rows = select_development_subset(frames, sequences)
    detection = [row for row in rows if row["role"] == "detection"]
    tracking = [row for row in rows if row["role"] == "tracking"]
    assert len(detection) == 24
    assert {row["video_id"] for row in detection} == {"rv-seq-03", "rv-seq-04", "rv-seq-05", "rv-seq-06"}
    assert all(row["split"] in {"train", "validation"} for row in detection)
    assert [int(row["source_frame"]) for row in tracking] == list(range(400, 415))
    assert {row["video_id"] for row in tracking} == {"rv-seq-05"}
    committed = list(csv.DictReader((ROOT / "evaluation" / "development_subset_manifest.csv").open()))
    assert rows == committed
