"""SQLite helpers for persistent processing jobs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from backend import settings

STATUSES = ("queued", "running", "completed", "failed")
REQUIRED_ARTIFACTS = (
    "annotated.mp4",
    "observations.csv",
    "events.csv",
    "metadata.json",
)
PLAYBACK_ARTIFACT = "playback.mp4"
# Artifacts listed when a job is fully completed and browser-ready.
COMPLETED_ARTIFACTS = REQUIRED_ARTIFACTS + (PLAYBACK_ARTIFACT,)
# Files the HTTP API is allowed to serve.
SERVED_ARTIFACTS = COMPLETED_ARTIFACTS


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path is not None else settings.JOB_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def init_db(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            video_id TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            started_at TEXT,
            finished_at TEXT,
            error TEXT,
            output_dir TEXT NOT NULL,
            artifacts TEXT NOT NULL DEFAULT '[]'
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            expires_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS login_attempts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            attempt_key TEXT NOT NULL,
            attempted_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_login_attempts_key_time "
        "ON login_attempts (attempt_key, attempted_at)"
    )
    connection.commit()


def row_to_job(row: sqlite3.Row | None) -> dict | None:
    if row is None:
        return None
    job = dict(row)
    job["artifacts"] = json.loads(job.get("artifacts") or "[]")
    return job


def count_active_jobs(connection: sqlite3.Connection) -> int:
    row = connection.execute(
        "SELECT COUNT(*) AS n FROM jobs WHERE status IN ('queued', 'running')"
    ).fetchone()
    return int(row["n"] if row is not None else 0)


def insert_job(
    connection: sqlite3.Connection,
    *,
    job_id: str,
    video_id: str,
    output_dir: str,
    created_at: str | None = None,
    max_active_jobs: int | None = None,
) -> dict:
    """Insert a queued job.

    When max_active_jobs is set, the count check and insert run under
    BEGIN IMMEDIATE so concurrent creates cannot bypass the limit.
    """

    created = created_at or utc_now()
    if max_active_jobs is None:
        connection.execute(
            """
            INSERT INTO jobs (
                job_id, video_id, status, created_at, started_at, finished_at,
                error, output_dir, artifacts
            )
            VALUES (?, ?, 'queued', ?, NULL, NULL, NULL, ?, '[]')
            """,
            (job_id, video_id, created, output_dir),
        )
        connection.commit()
        return get_job(connection, job_id)

    try:
        connection.execute("BEGIN IMMEDIATE")
        active = count_active_jobs(connection)
        if active >= max_active_jobs:
            connection.commit()
            raise RuntimeError("active job limit reached")
        connection.execute(
            """
            INSERT INTO jobs (
                job_id, video_id, status, created_at, started_at, finished_at,
                error, output_dir, artifacts
            )
            VALUES (?, ?, 'queued', ?, NULL, NULL, NULL, ?, '[]')
            """,
            (job_id, video_id, created, output_dir),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return get_job(connection, job_id)


def get_job(connection: sqlite3.Connection, job_id: str) -> dict | None:
    row = connection.execute(
        "SELECT * FROM jobs WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    return row_to_job(row)


def list_jobs(connection: sqlite3.Connection, *, limit: int) -> list[dict]:
    rows = connection.execute(
        "SELECT * FROM jobs ORDER BY created_at DESC, rowid DESC LIMIT ?",
        (limit,),
    ).fetchall()
    return [row_to_job(row) for row in rows]


def count_jobs(connection: sqlite3.Connection) -> int:
    return int(connection.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])


def has_recorded_analysis(job: dict) -> bool:
    """True when the row lists all analysis artifacts.

    A new job lists none, so a queued or running job with a full list only needs
    packaging. The worker relies on this to skip inference.
    """

    return set(REQUIRED_ARTIFACTS) <= set(job.get("artifacts") or [])


def requeue_for_packaging(
    connection: sqlite3.Connection, job_id: str, *, max_active_jobs: int
) -> dict | None:
    """Queue a finished job for packaging only. Returns None if it is not finished."""

    try:
        connection.execute("BEGIN IMMEDIATE")
        if count_active_jobs(connection) >= max_active_jobs:
            raise RuntimeError("active job limit reached")
        cursor = connection.execute(
            """
            UPDATE jobs
            SET status = 'queued', started_at = NULL, finished_at = NULL,
                error = NULL, artifacts = ?
            WHERE job_id = ? AND status IN ('failed', 'completed')
            """,
            (json.dumps(list(REQUIRED_ARTIFACTS)), job_id),
        )
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return get_job(connection, job_id) if cursor.rowcount == 1 else None


def claim_next_job(connection: sqlite3.Connection, *, started_at: str | None = None) -> dict | None:
    """Atomically move one queued job to running. Safe across concurrent workers."""

    started = started_at or utc_now()
    try:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            """
            SELECT job_id FROM jobs
            WHERE status = 'queued'
            ORDER BY created_at ASC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            connection.commit()
            return None
        job_id = row["job_id"]
        cursor = connection.execute(
            """
            UPDATE jobs
            SET status = 'running', started_at = ?, error = NULL
            WHERE job_id = ? AND status = 'queued'
            """,
            (started, job_id),
        )
        if cursor.rowcount != 1:
            connection.commit()
            return None
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    return get_job(connection, job_id)


def mark_completed(
    connection: sqlite3.Connection,
    job_id: str,
    *,
    artifacts: list[str],
    finished_at: str | None = None,
) -> dict | None:
    finished = finished_at or utc_now()
    connection.execute(
        """
        UPDATE jobs
        SET status = 'completed', finished_at = ?, error = NULL, artifacts = ?
        WHERE job_id = ?
        """,
        (finished, json.dumps(list(artifacts)), job_id),
    )
    connection.commit()
    return get_job(connection, job_id)


def mark_failed(
    connection: sqlite3.Connection,
    job_id: str,
    *,
    error: str,
    finished_at: str | None = None,
    artifacts: list[str] | None = None,
) -> dict | None:
    finished = finished_at or utc_now()
    connection.execute(
        """
        UPDATE jobs
        SET status = 'failed', finished_at = ?, error = ?, artifacts = ?
        WHERE job_id = ?
        """,
        (finished, error, json.dumps(list(artifacts or [])), job_id),
    )
    connection.commit()
    return get_job(connection, job_id)


def update_artifacts(
    connection: sqlite3.Connection,
    job_id: str,
    *,
    artifacts: list[str],
) -> dict | None:
    """Update artifact names without changing job status or timestamps."""

    connection.execute(
        """
        UPDATE jobs
        SET artifacts = ?
        WHERE job_id = ?
        """,
        (json.dumps(list(artifacts)), job_id),
    )
    connection.commit()
    return get_job(connection, job_id)


def fail_abandoned_running_jobs(
    connection: sqlite3.Connection,
    *,
    error: str = "worker interrupted before completion",
    finished_at: str | None = None,
    job_output_root: Path | None = None,
) -> int:
    """Mark leftover running jobs as failed.

    Call only after this process holds the exclusive worker lock so an active
    worker cannot have its in-flight jobs failed by accident.
    When job_output_root is provided, artifact names still present on disk are
    recorded (partial outputs are never treated as successful completion).
    """

    finished = finished_at or utc_now()
    rows = connection.execute(
        "SELECT job_id FROM jobs WHERE status = 'running'"
    ).fetchall()
    if not rows:
        return 0

    root = Path(job_output_root) if job_output_root is not None else None
    for row in rows:
        job_id = row["job_id"]
        artifacts: list[str] = []
        if root is not None:
            output_dir = root / job_id
            artifacts = [
                name
                for name in REQUIRED_ARTIFACTS
                if (output_dir / name).is_file() and (output_dir / name).stat().st_size > 0
            ]
        connection.execute(
            """
            UPDATE jobs
            SET status = 'failed', finished_at = ?, error = ?, artifacts = ?
            WHERE job_id = ? AND status = 'running'
            """,
            (finished, error, json.dumps(artifacts), job_id),
        )
    connection.commit()
    return len(rows)
