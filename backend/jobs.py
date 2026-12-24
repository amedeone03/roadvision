"""Create and inspect processing jobs for uploaded videos."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import HTTPException

from backend import settings
from backend.db import (
    PLAYBACK_ARTIFACT,
    REQUIRED_ARTIFACTS,
    connect,
    count_jobs,
    get_job,
    has_recorded_analysis,
    init_db,
    insert_job,
    list_jobs,
    requeue_for_packaging,
)
from backend.logging_config import get_logger
from backend.uploads import STORED_FILENAME, read_original_name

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


def _active_limit_error(exc: RuntimeError) -> Exception:
    if "active job limit" not in str(exc):
        return exc
    return HTTPException(
        status_code=503,
        detail="too many active jobs; wait for queued or running work to finish",
    )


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
            raise _active_limit_error(exc) from exc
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


def fetch_recent_jobs(limit: int) -> tuple[list[dict], int]:
    """Return the newest jobs and the total number of jobs."""

    with connect() as connection:
        init_db(connection)
        return list_jobs(connection, limit=limit), count_jobs(connection)


def _is_nonempty_file(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def playback_available(job: dict) -> bool:
    """True only when a nonempty playback.mp4 exists for a completed job."""

    return job.get("status") == "completed" and _is_nonempty_file(
        job_output_dir(job["job_id"]) / PLAYBACK_ARTIFACT
    )


def has_complete_analysis(job: dict) -> bool:
    """True when inference finished and all its files are still on disk.

    RoadVision writes metadata.json last, so a readable one means that the other
    files were finished too, even if the worker was interrupted afterwards.
    """

    output_dir = job_output_dir(job["job_id"])
    if not has_recorded_analysis(job) or not all(
        _is_nonempty_file(output_dir / name) for name in REQUIRED_ARTIFACTS
    ):
        return False
    try:
        document = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(document, dict)


def results_available(job: dict) -> bool:
    """Completed jobs, and failed jobs that only lack the browser video."""

    return job["status"] == "completed" or (
        job["status"] == "failed" and has_complete_analysis(job)
    )


def can_repackage(job: dict) -> bool:
    return (
        job["status"] in ("completed", "failed")
        and not playback_available(job)
        and has_complete_analysis(job)
    )


def repackage_job(job_id: str) -> dict:
    """Queue packaging for a finished analysis. The worker does not rerun inference."""

    job = fetch_job(job_id)
    if job["status"] in ("queued", "running"):
        raise HTTPException(status_code=409, detail="job is still active")
    if playback_available(job):
        raise HTTPException(status_code=409, detail="job already has a playback video")
    if not has_complete_analysis(job):
        raise HTTPException(
            status_code=409, detail="analysis files are incomplete; upload the video again"
        )
    with connect() as connection:
        try:
            queued = requeue_for_packaging(
                connection, job_id, max_active_jobs=settings.MAX_ACTIVE_JOBS
            )
        except RuntimeError as exc:
            raise _active_limit_error(exc) from exc
    if queued is None:
        raise HTTPException(status_code=409, detail="job is still active")
    logger.info("packaging requested job_id=%s", job_id)
    return queued


def public_job_view(job: dict) -> dict:
    """Shape a database row for the API. Absolute filesystem paths stay internal."""

    artifacts = list(job.get("artifacts") or [])
    return {
        "job_id": job["job_id"],
        "video_id": job["video_id"],
        "status": job["status"],
        "created_at": job["created_at"],
        "started_at": job.get("started_at"),
        "finished_at": job.get("finished_at"),
        "error": job.get("error"),
        "artifacts": artifacts,
        "playback_available": playback_available(job),
        "filename": read_original_name(job["video_id"]),
        "results_available": results_available(job),
        "can_repackage": can_repackage(job),
    }
