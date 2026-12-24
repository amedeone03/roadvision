"""Write H.264 video by piping raw frames into FFmpeg.

The interface matches the parts of ``cv2.VideoWriter`` that the
pipeline uses, plus ``finish()``, which reports a failed encode.
The result plays in browsers, so the worker does not encode the
annotated video a second time.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import numpy as np

# backend/video_packaging.py uses the same settings for older mp4v files.
ENCODER_ARGUMENTS = (
    "-c:v", "libx264",
    "-pix_fmt", "yuv420p",
    "-preset", "veryfast",
    "-crf", "23",
    "-movflags", "+faststart",
)


class VideoEncodeError(RuntimeError):
    """FFmpeg could not write the video."""


def build_command(path: Path, fps: float, size: tuple[int, int]) -> list[str]:
    width, height = size
    return [
        os.environ.get("ROADVISION_FFMPEG_BIN", "ffmpeg"),
        "-hide_banner", "-loglevel", "error", "-nostats", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}", "-framerate", repr(float(fps)),
        "-i", "pipe:0",
        *ENCODER_ARGUMENTS,
        "-an", "-f", "mp4", str(path),
    ]


class H264Writer:
    """Encode BGR frames of one size to an H.264 MP4 file."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        # yuv420p needs even sides. OpenCV's writer drops the odd edge too.
        self._width, self._height = size[0] & ~1, size[1] & ~1
        self._process = None
        try:
            # FFmpeg's errors go to this process's stderr, which is the
            # terminal or the worker's log.
            self._process = subprocess.Popen(
                build_command(path, fps, (self._width, self._height)),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
            )
        except OSError:
            pass

    def isOpened(self) -> bool:  # noqa: N802 - same name as cv2.VideoWriter
        return self._process is not None and self._process.poll() is None

    def write(self, frame) -> None:
        frame = np.ascontiguousarray(frame[: self._height, : self._width])
        try:
            self._process.stdin.write(frame.data)
        except OSError as exc:
            raise VideoEncodeError("FFmpeg stopped while encoding the video") from exc

    def finish(self) -> None:
        """Wait for the last frames and raise if the file is not complete."""

        process, self._process = self._process, None
        try:
            process.stdin.close()
        except OSError:
            pass  # The exit code below reports the failure.
        code = process.wait()
        if code != 0:
            raise VideoEncodeError(f"FFmpeg exited with code {code}")

    def release(self) -> None:
        """Stop an unfinished encode. Does nothing after ``finish()``."""

        process, self._process = self._process, None
        if process is None:
            return
        process.kill()
        try:
            process.stdin.close()
        except OSError:
            pass
        process.wait()
