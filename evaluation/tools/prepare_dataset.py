"""Turn source videos or ordered image folders into detection frames and tracking clips.

The sampler is the Phase 1.1 policy: six timeline bins, ten frames
each, Python's ``random.Random``, and the seed recorded on the
manifest. Tracking-window frames are excluded. An optional evaluation
interval limits which source frames the bins divide. The stored frame
numbers remain the original source indexes. A video's frame rate is
read from the container. A raw HEVC stream that the decoder reports
at 25 fps uses the manifest's 20 Hz dataset rate instead of that
fallback. An image folder has no clock, so its frame rate stays the
rate declared on the manifest. PNG and JPEG frames are copied as
bytes. This tool does not run RoadVision and does not invent labels.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import cv2


TOOLS = Path(__file__).resolve().parent
SCHEMA_PATH = TOOLS / "validate_evaluation.py"
FPS_TOLERANCE = 0.05
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
MANIFEST_FIELDS = (
    "video_id",
    "recording_group",
    "split",
    "role",
    "source_frame",
    "cvat_frame",
    "filename",
    "clip_filename",
    "width",
    "height",
    "fps",
    "source_sha256",
)


class PreparationError(Exception):
    """The source video or the manifest cannot be prepared as written."""


def _schema():
    existing = sys.modules.get("validate_evaluation")
    if existing is not None and getattr(existing, "__file__", None) == str(SCHEMA_PATH):
        return existing
    spec = importlib.util.spec_from_file_location("validate_evaluation", SCHEMA_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_evaluation"] = module
    spec.loader.exec_module(module)
    return module


def image_files(path: Path) -> list[Path]:
    """Return image files in lexicographic filename order.

    KITTI-style names such as ``000000.png`` sort in capture order.
    A folder whose names do not sort that way is not reordered here.
    """

    if not path.is_dir():
        raise PreparationError(f"{path} is not an image folder")
    files = [
        item for item in path.iterdir()
        if item.is_file() and item.suffix.lower() in IMAGE_SUFFIXES
    ]
    if not files:
        raise PreparationError(f"{path} does not contain PNG or JPEG frames")
    return sorted(files, key=lambda item: item.name)


def directory_sha256(files: list[Path]) -> str:
    """Hash filenames and bytes in the order ``image_files`` returns."""

    digest = hashlib.sha256()
    for file in files:
        digest.update(file.name.encode("utf-8"))
        digest.update(b"\0")
        with file.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def resolved_playback_fps(measured_fps: float, declared_fps: float, suffix: str) -> tuple[float, str]:
    """Return the rate used for timestamps and where that rate came from.

    A container whose rate matches the manifest is ``container``.
    Elementary HEVC often has no timing, and decoders then report 25 fps.
    comma2k19's road camera is 20 Hz, so that pair is ``dataset_nominal``.
    """

    if measured_fps > 0 and abs(measured_fps - declared_fps) <= FPS_TOLERANCE:
        return measured_fps, "container"
    raw_hevc_fallback = (
        suffix.lower() == ".hevc"
        and abs(measured_fps - 25.0) <= FPS_TOLERANCE
        and abs(declared_fps - 20.0) <= FPS_TOLERANCE
    )
    if raw_hevc_fallback:
        return declared_fps, "dataset_nominal"
    raise PreparationError(
        f"measured frame rate {measured_fps} does not match manifest fps {declared_fps}"
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracking_cvat_frame(source_frame: int, start_frame: int) -> int:
    """Map a 1-based source frame to a 0-based frame inside the clip.

    RoadVision frame ``start_frame`` is CVAT frame 0. A later CVAT
    index converts back by adding ``start_frame``.
    """

    if source_frame < start_frame:
        raise PreparationError(
            f"source frame {source_frame} is before tracking start {start_frame}"
        )
    return source_frame - start_frame


def detection_cvat_frames(source_frames: list[int]) -> list[tuple[int, int]]:
    """Number sorted detection frames from 0 in CVAT import order."""

    return [(frame, index) for index, frame in enumerate(sorted(source_frames))]


def load_sources(path: Path) -> dict[str, Path]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "video_id" not in reader.fieldnames or "path" not in reader.fieldnames:
            raise PreparationError(f"{path}: expected columns video_id and path")
        sources = {}
        for index, row in enumerate(reader, start=2):
            video_id = row["video_id"].strip()
            raw_path = row["path"].strip()
            if not video_id or not raw_path:
                raise PreparationError(f"{path}:{index}: video_id and path are required")
            if video_id in sources:
                raise PreparationError(f"{path}:{index}: video_id {video_id} is duplicated")
            sources[video_id] = Path(raw_path)
    return sources


def prepare_dataset(
    manifest_path: Path,
    sources: dict[str, Path],
    output_dir: Path,
    *,
    overwrite: bool = False,
    only: tuple[str, ...] = (),
) -> list[Path]:
    """Prepare each selected sequence and return the output directories."""

    schema = _schema()
    try:
        rows = schema.validate_manifest(manifest_path)
    except schema.EvaluationSchemaError as exc:
        raise PreparationError("\n".join(exc.errors)) from exc
    labels = schema.load_labels()
    selected = [row for row in rows if not only or row["video_id"] in only]
    if only and len(selected) != len(set(only)):
        known = {row["video_id"] for row in rows}
        missing = [video_id for video_id in only if video_id not in known]
        raise PreparationError(
            "Unknown video_id in --only: " + ", ".join(missing)
        )
    if not selected:
        raise PreparationError(f"{manifest_path}: no sequences were selected")
    missing_sources = [row["video_id"] for row in selected if row["video_id"] not in sources]
    if missing_sources:
        raise PreparationError(
            "Missing source videos for: " + ", ".join(missing_sources)
        )
    resolved: dict[str, Path] = {}
    for row in selected:
        path = sources[row["video_id"]].expanduser().resolve()
        if path.is_dir():
            image_files(path)
        elif not path.is_file():
            raise PreparationError(f"{row['video_id']}: source video does not exist: {path}")
        owner = resolved.get(str(path))
        if owner is not None:
            raise PreparationError(
                f"{row['video_id']} and {owner} point at the same source file"
            )
        resolved[str(path)] = row["video_id"]
        destination = output_dir / row["video_id"]
        if destination.exists() and not overwrite:
            raise PreparationError(
                f"{destination} already exists. Pass --overwrite to replace it."
            )
    written = []
    for row in selected:
        path = sources[row["video_id"]].expanduser().resolve()
        written.append(
            _prepare_one(row, path, output_dir, labels, schema, overwrite=overwrite)
        )
    return written


def _prepare_one(row, source: Path, output_dir: Path, labels, schema, *, overwrite: bool) -> Path:
    video_id = row["video_id"]
    expected = int(labels["sampling_bins"]) * int(labels["sampling_per_bin"])
    target = int(row["detection_frame_target"])
    if target != expected:
        raise PreparationError(
            f"{video_id} asks for {target} detection frames. "
            f"The sampling policy selects {expected} and is not reduced or expanded to fit."
        )
    start = int(row["tracking_start_frame"])
    end = int(row["tracking_end_frame"])
    excluded = tuple(range(start, end + 1)) if start else ()
    interval = schema.evaluation_interval(row)
    try:
        detection_frames = schema.stratified_frame_indices(
            int(row["frame_count"]),
            seed=int(row["sampling_seed"]),
            bins=int(labels["sampling_bins"]),
            per_bin=int(labels["sampling_per_bin"]),
            exclude=excluded,
            interval=interval,
        )
    except ValueError as exc:
        raise PreparationError(
            f"{video_id} is too short for {labels['sampling_bins']} bins "
            f"of {labels['sampling_per_bin']} detection frames "
            f"with the tracking window excluded: {exc}"
        ) from exc
    detection_frames = sorted(detection_frames)
    if set(detection_frames) & set(excluded):
        raise PreparationError(
            f"{video_id}: detection sampling included a tracking-window frame"
        )
    if source.is_dir():
        frames = image_files(source)
        checksum = directory_sha256(frames)
    else:
        frames = None
        checksum = file_sha256(source)
    destination = output_dir / video_id
    temporary = output_dir / f".{video_id}.partial"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    try:
        extractor = _extract_images if frames is not None else _extract
        metadata = extractor(
            row,
            source if frames is None else frames,
            temporary,
            detection_frames,
            checksum,
            labels,
            interval,
        )
        (temporary / "source_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    if destination.exists() and overwrite:
        shutil.rmtree(destination)
    temporary.rename(destination)
    return destination


def _extract(row, source, directory, detection_frames, checksum, labels, interval) -> dict:
    video_id = row["video_id"]
    start = int(row["tracking_start_frame"])
    end = int(row["tracking_end_frame"])
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise PreparationError(f"{video_id}: cannot read source video {source}")
    measured_fps = float(capture.get(cv2.CAP_PROP_FPS))
    declared_fps = float(row["fps"])
    try:
        playback_fps, fps_source = resolved_playback_fps(
            measured_fps, declared_fps, source.suffix
        )
    except PreparationError as exc:
        capture.release()
        raise PreparationError(f"{video_id}: {exc}") from exc
    wanted = set(detection_frames)
    if start:
        wanted.update(range(start, end + 1))
    found: dict[int, tuple[int, int]] = {}
    index = 0
    detection_dir = directory / "detection_frames"
    tracking_dir = directory / "tracking" / "frames"
    detection_dir.mkdir()
    if start:
        tracking_dir.mkdir(parents=True)
    clip_name = ""
    writer = None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            index += 1
            height, width = frame.shape[:2]
            if index == 1 and (width != int(row["width"]) or height != int(row["height"])):
                raise PreparationError(
                    f"{video_id}: measured resolution {width}x{height} does not match "
                    f"manifest {row['width']}x{row['height']}"
                )
            if index not in wanted:
                continue
            if index in detection_frames:
                filename = detection_dir / f"{video_id}_source_{index:06d}.png"
                if not cv2.imwrite(str(filename), frame):
                    raise PreparationError(f"{video_id}: could not write {filename.name}")
            if start and start <= index <= end:
                filename = tracking_dir / f"{video_id}_source_{index:06d}.png"
                if not cv2.imwrite(str(filename), frame):
                    raise PreparationError(f"{video_id}: could not write {filename.name}")
                if writer is None:
                    clip_name = f"{video_id}_source_{start:06d}-{end:06d}.mp4"
                    writer = cv2.VideoWriter(
                        str(directory / "tracking" / clip_name),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        playback_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise PreparationError(f"{video_id}: could not write the tracking clip")
                writer.write(frame)
            found[index] = (width, height)
            if len(found) == len(wanted) and index >= max(wanted):
                while True:
                    if not capture.read()[0]:
                        break
                    index += 1
                break
    finally:
        if writer is not None:
            writer.release()
        capture.release()
    declared_count = int(row["frame_count"])
    if index != declared_count:
        raise PreparationError(
            f"{video_id}: decoded {index} frames, but the manifest says {declared_count}. "
            "The file may be truncated."
        )
    missing = sorted(wanted - set(found))
    if missing:
        raise PreparationError(
            f"{video_id}: could not read source frames {missing[:5]}"
        )
    rows = _manifest_rows(row, detection_frames, found, checksum, playback_fps, clip_name, ".png")
    _write_table(directory / "extraction_manifest.csv", rows)
    duration = index / playback_fps
    first, last = interval if interval is not None else (1, index)
    return {
        "dataset_version": row["dataset_version"],
        "duration_seconds": round(duration, 6),
        "fps": playback_fps,
        "frame_count": index,
        "height": int(row["height"]),
        "recording_group": row["recording_group"],
        "sampling": {
            "bins": int(labels["sampling_bins"]),
            "detection_source_frames": detection_frames,
            "excluded_source_frames": list(range(start, end + 1)) if start else [],
            "per_bin": int(labels["sampling_per_bin"]),
            "rng": "random.Random",
            "seed": int(row["sampling_seed"]),
            "timeline_first_source_frame": first,
            "timeline_last_source_frame": last,
        },
        "source_path": str(source),
        "container_fps": measured_fps,
        "fps_source": fps_source,
        "source_sha256": checksum,
        "split": row["split"],
        "tracking": None
        if not start
        else {
            "clip_filename": f"tracking/{clip_name}",
            "cvat_frame_zero_is_source_frame": start,
            "length_frames": end - start + 1,
            "source_end_frame": end,
            "source_start_frame": start,
        },
        "video_id": video_id,
        "width": int(row["width"]),
    }


def _extract_images(row, files, directory, detection_frames, checksum, labels, interval) -> dict:
    """Copy ordered PNG or JPEG frames. The folder does not measure fps."""

    video_id = row["video_id"]
    start = int(row["tracking_start_frame"])
    end = int(row["tracking_end_frame"])
    declared_count = int(row["frame_count"])
    extension = files[0].suffix.lower()
    if any(file.suffix.lower() != extension for file in files):
        raise PreparationError(f"{video_id}: an image folder must use one extension")
    if len(files) != declared_count:
        raise PreparationError(
            f"{video_id}: the image folder has {len(files)} frames, "
            f"but the manifest says {declared_count}"
        )
    declared_fps = float(row["fps"])
    wanted = set(detection_frames)
    if start:
        wanted.update(range(start, end + 1))
    sample = cv2.imread(str(files[0]), cv2.IMREAD_COLOR)
    if sample is None:
        raise PreparationError(f"{video_id}: cannot read {files[0].name}")
    height, width = sample.shape[:2]
    if width != int(row["width"]) or height != int(row["height"]):
        raise PreparationError(
            f"{video_id}: measured resolution {width}x{height} does not match "
            f"manifest {row['width']}x{row['height']}"
        )
    detection_dir = directory / "detection_frames"
    tracking_dir = directory / "tracking" / "frames"
    detection_dir.mkdir()
    if start:
        tracking_dir.mkdir(parents=True)
    clip_name = ""
    writer = None
    found: dict[int, tuple[int, int]] = {}
    try:
        for index, source_file in enumerate(files, start=1):
            if index not in wanted:
                continue
            image = cv2.imread(str(source_file), cv2.IMREAD_COLOR)
            if image is None or image.shape[1] != width or image.shape[0] != height:
                raise PreparationError(
                    f"{video_id}: {source_file.name} is not a {width}x{height} frame"
                )
            if index in detection_frames:
                destination = detection_dir / f"{video_id}_source_{index:06d}{source_file.suffix.lower()}"
                shutil.copyfile(source_file, destination)
            if start and start <= index <= end:
                destination = tracking_dir / f"{video_id}_source_{index:06d}{source_file.suffix.lower()}"
                shutil.copyfile(source_file, destination)
                if writer is None:
                    clip_name = f"{video_id}_source_{start:06d}-{end:06d}.mp4"
                    writer = cv2.VideoWriter(
                        str(directory / "tracking" / clip_name),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        declared_fps,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise PreparationError(f"{video_id}: could not write the tracking clip")
                writer.write(image)
            found[index] = (width, height)
    finally:
        if writer is not None:
            writer.release()
    missing = sorted(wanted - set(found))
    if missing:
        raise PreparationError(f"{video_id}: could not read source frames {missing[:5]}")
    rows = _manifest_rows(
        row, detection_frames, found, checksum, declared_fps, clip_name, extension
    )
    _write_table(directory / "extraction_manifest.csv", rows)
    metadata = {
        "dataset_version": row["dataset_version"],
        "duration_seconds": round(declared_count / declared_fps, 6),
        "fps": declared_fps,
        "fps_source": "manifest",
        "frame_count": declared_count,
        "height": int(row["height"]),
        "recording_group": row["recording_group"],
        "sampling": {
            "bins": int(labels["sampling_bins"]),
            "detection_source_frames": detection_frames,
            "excluded_source_frames": list(range(start, end + 1)) if start else [],
            "per_bin": int(labels["sampling_per_bin"]),
            "rng": "random.Random",
            "seed": int(row["sampling_seed"]),
            "timeline_first_source_frame": 1 if interval is None else interval[0],
            "timeline_last_source_frame": declared_count if interval is None else interval[1],
        },
        "source_kind": "image_sequence",
        "source_path": str(files[0].parent),
        "source_sha256": checksum,
        "split": row["split"],
        "tracking": None
        if not start
        else {
            "clip_filename": f"tracking/{clip_name}",
            "clip_note": "The MP4 is a preview. The copied frames are the pictures to judge.",
            "cvat_frame_zero_is_source_frame": start,
            "length_frames": end - start + 1,
            "source_end_frame": end,
            "source_start_frame": start,
        },
        "video_id": video_id,
        "width": int(row["width"]),
    }
    return metadata


def _manifest_rows(row, detection_frames, found, checksum, fps, clip_name, extension):
    records = []
    start = int(row["tracking_start_frame"])
    for source_frame, cvat_frame in detection_cvat_frames(detection_frames):
        width, height = found[source_frame]
        records.append(
            _record(
                row,
                "detection",
                source_frame,
                cvat_frame,
                f"detection_frames/{row['video_id']}_source_{source_frame:06d}{extension}",
                "",
                width,
                height,
                fps,
                checksum,
            )
        )
    if start:
        end = int(row["tracking_end_frame"])
        for source_frame in range(start, end + 1):
            width, height = found[source_frame]
            records.append(
                _record(
                    row,
                    "tracking",
                    source_frame,
                    tracking_cvat_frame(source_frame, start),
                    f"tracking/frames/{row['video_id']}_source_{source_frame:06d}{extension}",
                    f"tracking/{clip_name}",
                    width,
                    height,
                    fps,
                    checksum,
                )
            )
    return records


def _record(row, role, source_frame, cvat_frame, filename, clip_filename, width, height, fps, checksum):
    return {
        "video_id": row["video_id"],
        "recording_group": row["recording_group"],
        "split": row["split"],
        "role": role,
        "source_frame": str(source_frame),
        "cvat_frame": str(cvat_frame),
        "filename": filename,
        "clip_filename": clip_filename,
        "width": str(width),
        "height": str(height),
        "fps": f"{fps:.6f}",
        "source_sha256": checksum,
    }


def _write_table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _parse_video_args(values: list[str]) -> dict[str, Path]:
    sources = {}
    for value in values:
        if "=" not in value:
            raise PreparationError(f"--video must look like video_id=path, not {value!r}")
        video_id, raw_path = value.split("=", 1)
        video_id = video_id.strip()
        if not video_id or not raw_path.strip():
            raise PreparationError(f"--video must look like video_id=path, not {value!r}")
        sources[video_id] = Path(raw_path.strip())
    return sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--sources", type=Path)
    parser.add_argument("--video", action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        sources = load_sources(args.sources) if args.sources else {}
        sources.update(_parse_video_args(args.video))
        written = prepare_dataset(
            args.manifest,
            sources,
            args.output,
            overwrite=args.overwrite,
            only=tuple(args.only),
        )
    except PreparationError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
