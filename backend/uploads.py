"""Save and validate uploaded MP4 videos for the local API."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import cv2
from fastapi import HTTPException, UploadFile

from backend import settings
from backend.limits import enforce_storage_quota
from backend.logging_config import get_logger

STORED_FILENAME = "video.mp4"
logger = get_logger("roadvision.uploads")


def _extension_is_mp4(filename: str | None) -> bool:
    if not filename:
        return False
    return Path(filename).suffix.lower() == ".mp4"


def _remove_incomplete(directory: Path) -> None:
    if directory.exists():
        shutil.rmtree(directory, ignore_errors=True)


def _validate_with_opencv(path: Path) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise HTTPException(status_code=400, detail="file is not a readable MP4 video")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise HTTPException(status_code=400, detail="file is not a readable MP4 video")
        ok, _frame = capture.read()
        if not ok:
            raise HTTPException(status_code=400, detail="file is not a readable MP4 video")
    finally:
        capture.release()


async def save_uploaded_video(upload: UploadFile) -> dict:
    """Stream an MP4 to disk, validate it, and return metadata for the API response.

    Oversized streams are rejected mid-write. Partial directories are removed.
    Each upload uses a fresh UUID directory with exist_ok=False so repeats cannot
    overwrite an existing upload tree.
    """

    original_name = upload.filename
    if original_name is None or original_name.strip() == "":
        raise HTTPException(status_code=400, detail="missing file")

    if not _extension_is_mp4(original_name):
        raise HTTPException(status_code=400, detail="only .mp4 uploads are supported")

    content_length = upload.headers.get("content-length")
    if content_length is not None:
        try:
            declared = int(content_length)
        except ValueError:
            declared = None
        else:
            if declared > settings.MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="upload exceeds the maximum size")

    # Rough pre-check using Content-Length when present; stream still enforces
    # MAX_UPLOAD_BYTES and a final quota check uses the written size.
    declared_for_quota = 0
    if content_length is not None:
        try:
            declared_for_quota = int(content_length)
        except ValueError:
            declared_for_quota = 0
    enforce_storage_quota(incoming_bytes=declared_for_quota)

    video_id = str(uuid.uuid4())
    destination_dir = settings.UPLOAD_ROOT / video_id
    destination = destination_dir / STORED_FILENAME
    size_bytes = 0

    try:
        try:
            destination_dir.mkdir(parents=True, exist_ok=False)
        except FileExistsError as exc:
            # UUID collision or leftover directory; never overwrite.
            raise HTTPException(
                status_code=500,
                detail="could not allocate upload storage",
            ) from exc

        with destination.open("wb") as handle:
            while True:
                chunk = await upload.read(settings.UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > settings.MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="upload exceeds the maximum size")
                try:
                    handle.write(chunk)
                except OSError as exc:
                    raise HTTPException(
                        status_code=500,
                        detail="could not write uploaded file",
                    ) from exc

        if size_bytes == 0:
            raise HTTPException(status_code=400, detail="uploaded file is empty")

        enforce_storage_quota(incoming_bytes=0)
        _validate_with_opencv(destination)
    except Exception:
        _remove_incomplete(destination_dir)
        raise

    logger.info("upload stored video_id=%s size_bytes=%s", video_id, size_bytes)
    return {
        "video_id": video_id,
        "filename": Path(original_name).name,
        "size_bytes": size_bytes,
        "status": "uploaded",
    }
