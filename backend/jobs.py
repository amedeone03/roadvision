"""Create and inspect processing jobs for uploaded videos."""

from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import HTTPException

from backend import settings
from backend.db import connect, get_job, init_db, insert_job
from backend.logging_config import get_logger
from backend.uploads import STORED_FILENAME

logger = get_logger("roadvision.jobs")


def is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except (TypeError, ValueError):
        return False
    return True


def uploaded_video_path(video_id: str) -> Path:
    return settings.UPLOAD_ROOT / video_id / STORED_FILENAME


def job_output_dir(job_id: str) -> Path:
    return settings.JOB_OUTPUT_ROOT / job_id


def ensure_database() -> None:
    with connect() as connection:
        init_db(connection)


def create_job(video_id: str) -> dict:
    if not is_uuid(video_id):
        raise HTTPException(status_code=400, detail="invalid video_id")

    video_path = uploaded_video_path(video_id)
    if not video_path.is_file():
        raise HTTPException(status_code=404, detail="unknown video_id")

    job_id = str(uuid.uuid4())
    output_dir = job_output_dir(job_id)
    # Store a relative POSIX path in the database; never expose absolute paths in API responses.
    relative_output = output_dir.as_posix()

    with connect() as connection:
        init_db(connection)
        try:
            job = insert_job(
                connection,
                job_id=job_id,
                video_id=video_id,
                output_dir=relative_output,
                max_active_jobs=settings.MAX_ACTIVE_JOBS,
            )
        except RuntimeError as exc:
            if "active job limit" in str(exc):
                raise HTTPException(
                    status_code=503,
                    detail="too many active jobs; wait for queued or running work to finish",
                ) from exc
            raise
    logger.info("job created job_id=%s video_id=%s", job_id, video_id)
    return job


def fetch_job(job_id: str) -> dict:
    if not is_uuid(job_id):
        raise HTTPException(status_code=400, detail="invalid job_id")

    with connect() as connection:
        init_db(connection)
        job = get_job(connection, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="unknown job_id")
    return job


def public_job_view(job: dict) -> dict:
    """Shape a database row for the API. Absolute filesystem paths stay internal."""

    artifacts = list(job.get("artifacts") or [])
    playback_path = job_output_dir(job["job_id"]) / "playback.mp4"
    playback_ready = (
        job.get("status") == "completed"
        and playback_path.is_file()
        and playback_path.stat().st_size > 0
    )
    return {
        "job_id": job["job_id"],
        "video_id": job["video_id"],
        "status": job["status"],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": job.get("error"),
        "artifacts": artifacts,
        "playback_available": playback_ready,
    }
