"""Convert OpenCV mp4v annotated videos into browser-playable H.264 MP4 files.

RoadVision still writes annotated.mp4 with OpenCV. This module packages a separate
playback.mp4 for Chrome/Safari/Firefox without changing perception algorithms.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from backend import settings
from backend.db import PLAYBACK_ARTIFACT

ANNOTATED_ARTIFACT = "annotated.mp4"

# The worker replaces this so that its shutdown also stops FFmpeg.
command_runner: Callable | None = None


def _run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    return (command_runner or subprocess.run)(command, **kwargs)


class PackagingError(RuntimeError):
    """Raised when browser packaging cannot produce a valid playback.mp4."""


def build_ffmpeg_command(source: Path, destination: Path) -> list[str]:
    return [
        settings.FFMPEG_BIN,
        "-y",
        "-i",
        str(source),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "fast",
        "-crf",
        "23",
        "-movflags",
        "+faststart",
        "-an",
        "-f",
        "mp4",
        str(destination),
    ]


def build_ffprobe_command(path: Path) -> list[str]:
    return [
        settings.FFPROBE_BIN,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=codec_name,pix_fmt",
        "-of",
        "json",
        str(path),
    ]


def ffmpeg_available() -> bool:
    return shutil.which(settings.FFMPEG_BIN) is not None and shutil.which(settings.FFPROBE_BIN) is not None


def probe_h264_yuv420p(path: Path) -> dict:
    """Return ffprobe stream fields. Raises PackagingError when validation fails."""

    command = build_ffprobe_command(path)
    try:
        completed = _run(
            command,
            capture_output=True,
            text=True,
            timeout=settings.PACKAGING_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        raise PackagingError(
            "ffprobe is not installed; install FFmpeg to enable browser playback"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise PackagingError(
            f"ffprobe timed out after {settings.PACKAGING_TIMEOUT_SECONDS} seconds"
        ) from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "ffprobe failed"
        raise PackagingError(f"could not validate playback video: {detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise PackagingError("ffprobe returned invalid JSON") from exc

    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not isinstance(streams, list) or not streams:
        raise PackagingError("playback video has no video stream")
    stream = streams[0]
    codec = stream.get("codec_name")
    pix_fmt = stream.get("pix_fmt")
    if codec != "h264":
        raise PackagingError(f"playback video codec is {codec!r}, expected h264")
    if pix_fmt != "yuv420p":
        raise PackagingError(f"playback video pixel format is {pix_fmt!r}, expected yuv420p")
    return {"codec_name": codec, "pix_fmt": pix_fmt}


def is_valid_playback(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        probe_h264_yuv420p(path)
    except PackagingError:
        return False
    return True


def package_for_browser(
    output_dir: Path,
    *,
    force: bool = False,
) -> Path:
    """Create output_dir/playback.mp4 from annotated.mp4.

    Leaves annotated.mp4 untouched. Cleans up incomplete playback files on failure.
    """

    annotated = output_dir / ANNOTATED_ARTIFACT
    playback = output_dir / PLAYBACK_ARTIFACT
    # Keep a .mp4 suffix so FFmpeg can select the MP4 muxer without guessing.
    temporary = output_dir / "playback.packaging.mp4"

    if not annotated.is_file() or annotated.stat().st_size <= 0:
        raise PackagingError("annotated.mp4 is missing or empty")

    if not force and is_valid_playback(playback):
        return playback

    if not ffmpeg_available():
        raise PackagingError(
            "ffmpeg/ffprobe are not installed; install FFmpeg to enable browser playback"
        )

    temporary.unlink(missing_ok=True)
    command = build_ffmpeg_command(annotated, temporary)
    try:
        completed = _run(
            command,
            capture_output=True,
            text=True,
            timeout=settings.PACKAGING_TIMEOUT_SECONDS,
            check=False,
        )
    except FileNotFoundError as exc:
        temporary.unlink(missing_ok=True)
        raise PackagingError(
            "ffmpeg is not installed; install FFmpeg to enable browser playback"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        temporary.unlink(missing_ok=True)
        playback.unlink(missing_ok=True)
        raise PackagingError(
            f"video packaging timed out after {settings.PACKAGING_TIMEOUT_SECONDS} seconds"
        ) from exc
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    if completed.returncode != 0:
        temporary.unlink(missing_ok=True)
        detail = completed.stderr.strip() or completed.stdout.strip() or "ffmpeg failed"
        raise PackagingError(f"ffmpeg failed: {detail}")

    if not temporary.is_file() or temporary.stat().st_size <= 0:
        temporary.unlink(missing_ok=True)
        raise PackagingError("ffmpeg produced an empty playback file")

    try:
        probe_h264_yuv420p(temporary)
        temporary.replace(playback)
        probe_h264_yuv420p(playback)
    except Exception:
        temporary.unlink(missing_ok=True)
        if playback.exists() and not is_valid_playback(playback):
            playback.unlink(missing_ok=True)
        raise

    return playback
