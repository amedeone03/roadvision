"""Copy a tracking-frame prefix for a CVAT pilot.

The copy is the original PNG bytes. This tool does not decode, resize,
or run a detector. CVAT indexes stay the values already stored in
``extraction_manifest.csv``. A range whose first row is not CVAT frame
0 is refused, because a newly uploaded task would number that file 0
and the existing map would point at a different source frame.

``write_tracking_video`` encodes those copied PNGs, in ``frame_map.csv``
order, as a lossless H.264 RGB MP4. CVAT creates an interpolation task
only from a video. The PNGs stay the pictures used to check a box.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


MAP_FIELDS = (
    "cvat_frame",
    "source_frame",
    "video_id",
    "width",
    "height",
    "filename",
    "source_sha256",
)
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
VIDEO_NAME = "roadvision_tracking_pilot.mp4"
VIDEO_FPS = "30000/1001"
VIDEO_CODEC = "libx264rgb"
VIDEO_PIX_FMT = "rgb24"
VIDEO_CRF = "0"
VIDEO_PRESET = "medium"


class TrackingPilotError(Exception):
    """The tracking pilot frames could not be prepared."""


def prepare_tracking_pilot(
    sequence_dir: Path,
    output_dir: Path,
    *,
    count: int = 20,
    overwrite: bool = False,
) -> dict:
    """Copy ``count`` consecutive tracking PNGs and write their frame map."""

    if count < 1:
        raise TrackingPilotError("count must be at least 1")
    sequence_dir = sequence_dir.resolve()
    extraction_path = sequence_dir / "extraction_manifest.csv"
    metadata_path = sequence_dir / "source_metadata.json"
    rows = _tracking_rows(extraction_path)
    metadata = _metadata(metadata_path)
    selected = _select_prefix(rows, count)
    if output_dir.exists():
        if not overwrite:
            raise TrackingPilotError(f"{output_dir} already exists")
        if output_dir.resolve() == sequence_dir:
            raise TrackingPilotError("refusing to replace the sequence directory")
    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for row in selected:
        source = sequence_dir / row["filename"]
        if not source.is_file():
            raise TrackingPilotError(f"missing source frame: {source}")
        width, height = _png_size(source)
        if width != int(row["width"]) or height != int(row["height"]):
            raise TrackingPilotError(
                f"{source.name} is {width}x{height}, extraction says "
                f"{row['width']}x{row['height']}"
            )
        if row["source_sha256"] != metadata["source_sha256"]:
            raise TrackingPilotError(
                f"{source.name} checksum does not match source_metadata.json"
            )
        if row["video_id"] != metadata["video_id"]:
            raise TrackingPilotError(
                f"{source.name} video id does not match source_metadata.json"
            )
        destination = frames_dir / source.name
        shutil.copy2(source, destination)
        if _sha256(source) != _sha256(destination):
            raise TrackingPilotError(f"copy of {source.name} does not match the source bytes")
        written.append({
            "cvat_frame": str(int(row["cvat_frame"])),
            "source_frame": str(int(row["source_frame"])),
            "video_id": row["video_id"],
            "width": str(width),
            "height": str(height),
            "filename": source.name,
            "source_sha256": row["source_sha256"],
        })
    map_path = output_dir / "frame_map.csv"
    _write_table(map_path, written)
    return {
        "frames": len(written),
        "cvat_frame_start": int(written[0]["cvat_frame"]),
        "cvat_frame_end": int(written[-1]["cvat_frame"]),
        "source_frame_start": int(written[0]["source_frame"]),
        "source_frame_end": int(written[-1]["source_frame"]),
        "video_id": written[0]["video_id"],
        "width": int(written[0]["width"]),
        "height": int(written[0]["height"]),
        "source_sha256": written[0]["source_sha256"],
        "frame_map": str(map_path),
    }


def _tracking_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise TrackingPilotError(f"Extraction manifest does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = (
            "video_id", "role", "source_frame", "cvat_frame", "filename",
            "width", "height", "source_sha256",
        )
        if reader.fieldnames is None or any(name not in reader.fieldnames for name in required):
            raise TrackingPilotError(f"{path} is missing extraction columns")
        rows = [row for row in reader if row["role"] == "tracking"]
    if not rows:
        raise TrackingPilotError(f"{path} has no tracking rows")
    video_ids = {row["video_id"] for row in rows}
    if len(video_ids) != 1:
        raise TrackingPilotError(f"{path} has tracking rows for {sorted(video_ids)}")
    rows.sort(key=lambda row: int(row["source_frame"]))
    return rows


def _metadata(path: Path) -> dict:
    if not path.is_file():
        raise TrackingPilotError(f"Source metadata does not exist: {path}")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    if "video_id" not in metadata or "source_sha256" not in metadata:
        raise TrackingPilotError(f"{path} is missing video_id or source_sha256")
    return metadata


def _select_prefix(rows: list[dict[str, str]], count: int) -> list[dict[str, str]]:
    if count > len(rows):
        raise TrackingPilotError(
            f"the tracking window has {len(rows)} frames, which is fewer than {count}"
        )
    selected = rows[:count]
    expected_source = int(selected[0]["source_frame"])
    for offset, row in enumerate(selected):
        source_frame = int(row["source_frame"])
        cvat_frame = int(row["cvat_frame"])
        if source_frame != expected_source + offset:
            raise TrackingPilotError(
                f"tracking source frames are not consecutive at {source_frame}"
            )
        if cvat_frame != offset:
            raise TrackingPilotError(
                f"source frame {source_frame} is CVAT frame {cvat_frame}. "
                "A new task would number the first uploaded file 0, so this "
                "range cannot be prepared without a different extraction map."
            )
    return selected


def _png_size(path: Path) -> tuple[int, int]:
    header = path.read_bytes()[:24]
    if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise TrackingPilotError(f"{path.name} is not a PNG")
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    if width < 1 or height < 1:
        raise TrackingPilotError(f"{path.name} has an empty PNG header")
    return width, height


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_tracking_video(
    pilot_dir: Path,
    output_path: Path | None = None,
    *,
    fps: str = VIDEO_FPS,
) -> dict:
    """Encode ``frame_map.csv`` order into a lossless MP4.

    The PNG files are read and left unchanged. The encoder is FFmpeg
    ``libx264rgb`` at CRF 0, so a decoded frame is the source PNG.
    """

    pilot_dir = pilot_dir.resolve()
    frames_dir = pilot_dir / "frames"
    rows = _frame_map(pilot_dir / "frame_map.csv")
    paths = []
    width = height = None
    before = {}
    for row in rows:
        path = frames_dir / row["filename"]
        if not path.is_file():
            raise TrackingPilotError(f"missing prepared frame: {path}")
        frame_width, frame_height = _png_size(path)
        if int(row["width"]) != frame_width or int(row["height"]) != frame_height:
            raise TrackingPilotError(
                f"{path.name} is {frame_width}x{frame_height}, "
                f"frame map says {row['width']}x{row['height']}"
            )
        if width is None:
            width, height = frame_width, frame_height
        elif (frame_width, frame_height) != (width, height):
            raise TrackingPilotError(f"{path.name} changes resolution inside the pilot")
        paths.append(path)
        before[path] = _sha256(path)
    destination = output_path or (pilot_dir / VIDEO_NAME)
    if destination.exists() and destination.is_dir():
        raise TrackingPilotError(f"{destination} is a directory")
    ffmpeg = _ffmpeg_executable()
    temporary = destination.with_suffix(destination.suffix + ".partial")
    script = pilot_dir / ".video_concat.txt"
    try:
        _write_concat(script, paths)
        command = [
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0",
            "-r", fps,
            "-i", str(script),
            "-frames:v", str(len(paths)),
            "-c:v", VIDEO_CODEC,
            "-crf", VIDEO_CRF,
            "-preset", VIDEO_PRESET,
            "-pix_fmt", VIDEO_PIX_FMT,
            "-g", "1",
            "-an",
            "-movflags", "+faststart",
            "-f", "mp4",
            str(temporary),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise TrackingPilotError(f"ffmpeg failed: {detail}")
        measured = _decoded_difference(temporary, paths, width, height)
    finally:
        script.unlink(missing_ok=True)
    for path, digest in before.items():
        if _sha256(path) != digest:
            temporary.unlink(missing_ok=True)
            raise TrackingPilotError(f"encoding changed {path.name}")
    if measured["frames"] != len(paths) or measured["max_abs_diff"] != 0:
        temporary.unlink(missing_ok=True)
        raise TrackingPilotError(
            f"decoded video has {measured['frames']} frames and "
            f"max pixel difference {measured['max_abs_diff']}"
        )
    temporary.replace(destination)
    measured.update({
        "path": str(destination),
        "codec": VIDEO_CODEC,
        "pix_fmt": VIDEO_PIX_FMT,
        "crf": VIDEO_CRF,
        "preset": VIDEO_PRESET,
        "gop": 1,
        "fps": fps,
        "fps_float": 30000 / 1001 if fps == VIDEO_FPS else None,
        "width": width,
        "height": height,
        "cvat_frame_start": int(rows[0]["cvat_frame"]),
        "cvat_frame_end": int(rows[-1]["cvat_frame"]),
        "source_frame_start": int(rows[0]["source_frame"]),
        "source_frame_end": int(rows[-1]["source_frame"]),
        "video_id": rows[0]["video_id"],
    })
    return measured


def _frame_map(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise TrackingPilotError(f"Frame map does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = ("cvat_frame", "source_frame", "video_id", "width", "height", "filename")
    if not rows or any(name not in rows[0] for name in required):
        raise TrackingPilotError(f"{path} is missing frame-map columns")
    rows.sort(key=lambda row: int(row["cvat_frame"]))
    for index, row in enumerate(rows):
        if int(row["cvat_frame"]) != index:
            raise TrackingPilotError(
                f"{path} CVAT frame {row['cvat_frame']} is not the contiguous index {index}"
            )
    return rows


def _ffmpeg_executable() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise TrackingPilotError(
            "ffmpeg is required to encode the tracking video"
        ) from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _write_concat(path: Path, frames: list[Path]) -> None:
    lines = ["ffconcat version 1.0"]
    for frame in frames:
        escaped = str(frame.resolve()).replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _decoded_difference(video: Path, frames: list[Path], width: int, height: int) -> dict:
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise TrackingPilotError(f"could not decode {video}")
    reported_fps = float(capture.get(cv2.CAP_PROP_FPS))
    per_frame = []
    index = 0
    max_diff = 0
    changed = 0
    total_mean = 0.0
    while True:
        ok, decoded = capture.read()
        if not ok:
            break
        if index >= len(frames):
            index += 1
            continue
        if decoded.shape[1] != width or decoded.shape[0] != height:
            capture.release()
            raise TrackingPilotError(
                f"decoded frame {index} is {decoded.shape[1]}x{decoded.shape[0]}"
            )
        source = cv2.imread(str(frames[index]), cv2.IMREAD_COLOR)
        if source is None:
            capture.release()
            raise TrackingPilotError(f"could not read {frames[index].name}")
        difference = cv2.absdiff(source, decoded)
        frame_max = int(difference.max())
        frame_changed = int((difference.sum(axis=2) > 0).sum())
        frame_mean = float(difference.mean())
        per_frame.append({
            "index": index,
            "max_abs_diff": frame_max,
            "mean_abs_diff": frame_mean,
            "changed_pixels": frame_changed,
        })
        max_diff = max(max_diff, frame_max)
        changed += frame_changed
        total_mean += frame_mean
        index += 1
    capture.release()
    return {
        "frames": index,
        "decoded_fps": reported_fps,
        "max_abs_diff": max_diff,
        "mean_abs_diff": (total_mean / index) if index else None,
        "changed_pixels": changed,
        "per_frame": per_frame,
    }


def _write_table(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MAP_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--encode",
        type=Path,
        help="Encode roadvision_tracking_pilot.mp4 from an existing pilot directory",
    )
    parser.add_argument("--fps", default=VIDEO_FPS)
    args = parser.parse_args(argv)
    try:
        if args.encode:
            result = write_tracking_video(args.encode, fps=args.fps)
        else:
            if args.sequence is None or args.output is None:
                parser.error("--sequence and --output are required unless --encode is set")
            result = prepare_tracking_pilot(
                args.sequence, args.output, count=args.count, overwrite=args.overwrite,
            )
    except TrackingPilotError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.encode:
        print(
            f"Encoded {result['frames']} frames to {result['path']}: "
            f"{result['codec']} CRF {result['crf']} {result['pix_fmt']} "
            f"at {result['fps']} ({result['decoded_fps']} decoded), "
            f"{result['width']}x{result['height']}, "
            f"CVAT {result['cvat_frame_start']}-{result['cvat_frame_end']} "
            f"source {result['source_frame_start']}-{result['source_frame_end']}, "
            f"max pixel difference {result['max_abs_diff']}"
        )
        return 0
    print(
        f"Prepared {result['frames']} frames for {result['video_id']}: "
        f"CVAT {result['cvat_frame_start']}-{result['cvat_frame_end']} "
        f"are source {result['source_frame_start']}-{result['source_frame_end']} "
        f"at {result['width']}x{result['height']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
