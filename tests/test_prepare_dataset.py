"""Dataset preparation without a dashcam recording or a model."""

import csv
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def _load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


prepare = _load("prepare_dataset", "evaluation/tools/prepare_dataset.py")
schema = _load("validate_evaluation", "evaluation/tools/validate_evaluation.py")

FIELDS = (
    "dataset_version,video_id,recording_group,split,source,width,height,fps,"
    "frame_count,sampling_seed,scene_tags,detection_frame_target,"
    "tracking_start_frame,tracking_end_frame"
).split(",")


def test_pilot_manifest_stays_out_of_the_test_split():
    rows = schema.validate_manifest(ROOT / "evaluation" / "pilot_manifest.csv")

    assert rows[0]["split"] == "historical"
    assert rows[0]["video_id"] == "rv-historical-01"
    assert int(rows[0]["tracking_end_frame"]) - int(rows[0]["tracking_start_frame"]) + 1 == 90


def test_sampling_extraction_and_overwrite(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video, 180, size=(32, 24), fps=10)
    manifest = _manifest(tmp_path, frame_count=180, width=32, height=24, fps=10, start=20, end=34)
    output = tmp_path / "prepared"
    first = prepare.prepare_dataset(
        manifest,
        {"rv-synth-01": video},
        output,
    )[0]
    second_error = _raises(lambda: prepare.prepare_dataset(manifest, {"rv-synth-01": video}, output))
    second = prepare.prepare_dataset(
        manifest,
        {"rv-synth-01": video},
        output,
        overwrite=True,
    )[0]

    rows = list(csv.DictReader((first / "extraction_manifest.csv").open(encoding="utf-8")))
    detection = [int(row["source_frame"]) for row in rows if row["role"] == "detection"]
    tracking = [int(row["source_frame"]) for row in rows if row["role"] == "tracking"]
    expected = schema.stratified_frame_indices(180, seed=20261122, exclude=tuple(range(20, 35)))
    metadata = json.loads((first / "source_metadata.json").read_text(encoding="utf-8"))

    assert detection == expected
    assert set(detection).isdisjoint(range(20, 35))
    assert tracking == list(range(20, 35))
    assert [int(row["cvat_frame"]) for row in rows if row["role"] == "tracking"] == list(range(15))
    assert [int(row["cvat_frame"]) for row in rows if row["role"] == "detection"] == list(range(60))
    assert prepare.tracking_cvat_frame(20, 20) == 0
    assert metadata["source_sha256"] == prepare.file_sha256(video)
    assert metadata["width"] == 32
    assert metadata["height"] == 24
    assert metadata["frame_count"] == 180
    assert abs(metadata["fps"] - 10) <= prepare.FPS_TOLERANCE
    assert metadata["sampling"]["rng"] == "random.Random"
    assert metadata["sampling"]["seed"] == 20261122
    image = cv2.imread(str(first / "detection_frames" / f"rv-synth-01_source_{detection[0]:06d}.png"))
    assert image.shape == (24, 32, 3)
    assert "already exists" in second_error
    assert (first / "extraction_manifest.csv").read_bytes() == (
        second / "extraction_manifest.csv"
    ).read_bytes()
    assert (first / "source_metadata.json").read_bytes() == (
        second / "source_metadata.json"
    ).read_bytes()


def test_short_truncated_and_unreadable_sources(tmp_path):
    video = tmp_path / "short.mp4"
    _write_video(video, 60, size=(32, 24), fps=10)
    short = _manifest(tmp_path, frame_count=60, width=32, height=24, fps=10, start=1, end=10)
    truncated = _manifest(
        tmp_path,
        frame_count=999,
        width=32,
        height=24,
        fps=10,
        start=0,
        end=0,
        name="truncated.csv",
    )
    text = tmp_path / "notes.txt"
    text.write_text("not a video", encoding="utf-8")
    missing = tmp_path / "missing.mp4"

    assert "too short" in _raises(
        lambda: prepare.prepare_dataset(short, {"rv-synth-01": video}, tmp_path / "out-short")
    )
    assert "truncated" in _raises(
        lambda: prepare.prepare_dataset(truncated, {"rv-synth-01": video}, tmp_path / "out-cut")
    )
    assert "cannot read" in _raises(
        lambda: prepare.prepare_dataset(truncated, {"rv-synth-01": text}, tmp_path / "out-text")
    )
    assert "does not exist" in _raises(
        lambda: prepare.prepare_dataset(truncated, {"rv-synth-01": missing}, tmp_path / "out-missing")
    )


def test_recording_group_conflict_is_rejected(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video, 180, size=(32, 24), fps=10)
    manifest = tmp_path / "manifest.csv"
    rows = [
        _row(frame_count=180, width=32, height=24, fps=10, start=0, end=0),
        _row(
            video_id="rv-synth-02",
            group="group-synth",
            split="validation",
            frame_count=180,
            width=32,
            height=24,
            fps=10,
            start=0,
            end=0,
        ),
    ]
    _write_manifest(manifest, rows)

    message = _raises(
        lambda: prepare.prepare_dataset(
            manifest,
            {"rv-synth-01": video, "rv-synth-02": video},
            tmp_path / "out",
        )
    )

    assert "recording_group" in message


def test_a_changed_file_has_a_new_checksum(tmp_path):
    original = tmp_path / "original.mp4"
    copy = tmp_path / "copy.mp4"
    _write_video(original, 180, size=(32, 24), fps=10)
    copy.write_bytes(original.read_bytes() + b"\x00")
    manifest = _manifest(tmp_path, frame_count=180, width=32, height=24, fps=10, start=0, end=0)

    first = prepare.prepare_dataset(manifest, {"rv-synth-01": original}, tmp_path / "a")[0]
    try:
        prepare.prepare_dataset(manifest, {"rv-synth-01": copy}, tmp_path / "b")
    except prepare.PreparationError:
        changed = prepare.file_sha256(copy)
    else:
        second = json.loads((tmp_path / "b" / "rv-synth-01" / "source_metadata.json").read_text())
        changed = second["source_sha256"]

    stored = json.loads((first / "source_metadata.json").read_text(encoding="utf-8"))
    assert stored["source_sha256"] == prepare.file_sha256(original)
    assert changed != stored["source_sha256"]


def test_raw_hevc_fallback_is_not_treated_as_the_camera_rate():
    rate, source = prepare.resolved_playback_fps(25.0, 20.0, ".hevc")

    assert rate == 20.0
    assert source == "dataset_nominal"
    assert prepare.resolved_playback_fps(30.0, 30.0, ".ogv") == (30.0, "container")
    assert "does not match" in _playback_error(25.0, 20.0, ".mp4")
    assert "does not match" in _playback_error(30.0, 20.0, ".hevc")


def test_evaluation_interval_samples_original_source_frames(tmp_path):
    video = tmp_path / "clip.mp4"
    _write_video(video, 180, size=(32, 24), fps=10)
    row = _row(frame_count=180, width=32, height=24, fps=10, start=160, end=164)
    row["evaluation_start_frame"] = "41"
    row["evaluation_end_frame"] = "180"
    manifest = tmp_path / "interval.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=FIELDS + ["evaluation_start_frame", "evaluation_end_frame"],
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(row)
    output = prepare.prepare_dataset(manifest, {"rv-synth-01": video}, tmp_path / "out")[0]
    rows = list(csv.DictReader((output / "extraction_manifest.csv").open(encoding="utf-8")))
    detection = [int(item["source_frame"]) for item in rows if item["role"] == "detection"]
    expected = schema.stratified_frame_indices(
        180,
        seed=20261122,
        exclude=tuple(range(160, 165)),
        interval=(41, 180),
    )
    metadata = json.loads((output / "source_metadata.json").read_text(encoding="utf-8"))

    assert detection == expected
    assert all(41 <= frame <= 180 for frame in detection)
    assert set(detection).isdisjoint(range(160, 165))
    assert metadata["sampling"]["timeline_first_source_frame"] == 41
    assert metadata["sampling"]["timeline_last_source_frame"] == 180
    assert metadata["fps_source"] == "container"


def test_image_folder_copies_frames_in_filename_order(tmp_path):
    folder = tmp_path / "frames"
    folder.mkdir()
    for index in range(180):
        image = np.zeros((24, 32, 3), dtype=np.uint8)
        image[0, 0, 2] = index % 256
        cv2.imwrite(str(folder / f"{index:06d}.png"), image)
    (folder / "notes.txt").write_text("ignore", encoding="utf-8")
    manifest = _manifest(tmp_path, frame_count=180, width=32, height=24, fps=10, start=20, end=34)
    output = prepare.prepare_dataset(
        manifest,
        {"rv-synth-01": folder},
        tmp_path / "prepared",
    )[0]

    rows = list(csv.DictReader((output / "extraction_manifest.csv").open(encoding="utf-8")))
    detection = [row for row in rows if row["role"] == "detection"]
    copied = output / detection[0]["filename"]
    source_frame = int(detection[0]["source_frame"])
    metadata = json.loads((output / "source_metadata.json").read_text(encoding="utf-8"))

    assert copied.read_bytes() == (folder / f"{source_frame - 1:06d}.png").read_bytes()
    assert metadata["fps_source"] == "manifest"
    assert metadata["source_kind"] == "image_sequence"
    assert metadata["source_sha256"] == prepare.directory_sha256(prepare.image_files(folder))
    assert "999" in _raises(
        lambda: prepare.prepare_dataset(
            _manifest(
                tmp_path,
                frame_count=999,
                width=32,
                height=24,
                fps=10,
                start=0,
                end=0,
                name="short-folder.csv",
            ),
            {"rv-synth-01": folder},
            tmp_path / "short-folder",
        )
    )


def _playback_error(measured, declared, suffix) -> str:
    try:
        prepare.resolved_playback_fps(measured, declared, suffix)
    except prepare.PreparationError as exc:
        return str(exc)
    raise AssertionError("the frame rate was accepted")


def _raises(function) -> str:
    try:
        function()
    except prepare.PreparationError as exc:
        return str(exc)
    raise AssertionError("the preparation call was accepted")


def _manifest(directory, **overrides):
    path = directory / overrides.pop("name", "manifest.csv")
    _write_manifest(path, [_row(**overrides)])
    return path


def _write_manifest(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _row(**overrides):
    row = {
        "dataset_version": "0.1.0",
        "video_id": "rv-synth-01",
        "recording_group": "group-synth",
        "split": "train",
        "source": "owned",
        "width": "32",
        "height": "24",
        "fps": "10",
        "frame_count": "180",
        "sampling_seed": "20261122",
        "scene_tags": "synthetic",
        "detection_frame_target": "60",
        "tracking_start_frame": "0",
        "tracking_end_frame": "0",
    }
    for key, value in overrides.items():
        if key == "group":
            row["recording_group"] = value
        elif key == "start":
            row["tracking_start_frame"] = str(value)
        elif key == "end":
            row["tracking_end_frame"] = str(value)
        else:
            row[key] = str(value) if not isinstance(value, str) else value
    return row


def _write_video(path, count, *, size, fps):
    width, height = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError("Could not create the synthetic test video")
    try:
        for index in range(count):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 1] = index % 256
            frame[0, 0, 2] = index % 256
            writer.write(frame)
    finally:
        writer.release()
