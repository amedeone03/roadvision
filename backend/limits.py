"""Login rate limits, active-job caps, and storage quotas.

Login attempts are persisted in SQLite so limits survive process restarts.
In-memory alternatives would reset on restart and are not used here.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi import HTTPException, Request

from backend import settings
from backend.db import connect, init_db, utc_now
from backend.logging_config import get_logger

logger = get_logger("roadvision.limits")


def client_attempt_key(request: Request) -> str:
    """Stable, non-reversible key for rate limiting (hashed client address)."""

    host = request.client.host if request.client else "unknown"
    digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:32]
    return f"ip:{digest}"


def record_login_failure(request: Request) -> None:
    key = client_attempt_key(request)
    with connect() as connection:
        init_db(connection)
        connection.execute(
            "INSERT INTO login_attempts (attempt_key, attempted_at) VALUES (?, ?)",
            (key, utc_now()),
        )
        # Keep the table small.
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=2)
        ).replace(microsecond=0).isoformat()
        connection.execute(
            "DELETE FROM login_attempts WHERE attempted_at < ?",
            (cutoff,),
        )
        connection.commit()


def clear_login_failures(request: Request) -> None:
    key = client_attempt_key(request)
    with connect() as connection:
        init_db(connection)
        connection.execute("DELETE FROM login_attempts WHERE attempt_key = ?", (key,))
        connection.commit()


def enforce_login_rate_limit(request: Request) -> None:
    key = client_attempt_key(request)
    window_start = (
        datetime.now(timezone.utc)
        - timedelta(seconds=max(settings.LOGIN_RATE_LIMIT_WINDOW_SECONDS, 1))
    ).replace(microsecond=0).isoformat()
    with connect() as connection:
        init_db(connection)
        row = connection.execute(
            """
            SELECT COUNT(*) AS n FROM login_attempts
            WHERE attempt_key = ? AND attempted_at >= ?
            """,
            (key, window_start),
        ).fetchone()
    count = int(row["n"] if row is not None else 0)
    if count >= settings.LOGIN_RATE_LIMIT_ATTEMPTS:
        logger.warning("login rate limit exceeded")
        raise HTTPException(status_code=429, detail="too many login attempts; try again later")


def directory_byte_size(root: Path) -> int:
    if not root.exists():
        return 0
    total = 0
    for path in root.rglob("*"):
        try:
            if path.is_file() and not path.is_symlink():
                # Stay inside the managed root.
                path.resolve().relative_to(root.resolve())
                total += path.stat().st_size
        except (OSError, ValueError):
            continue
    return total


def current_storage_bytes() -> int:
    return directory_byte_size(settings.UPLOAD_ROOT) + directory_byte_size(
        settings.JOB_OUTPUT_ROOT
    )


def enforce_storage_quota(*, incoming_bytes: int = 0) -> None:
    used = current_storage_bytes()
    if used + max(incoming_bytes, 0) > settings.MAX_STORAGE_BYTES:
        logger.warning("storage quota exceeded used=%s incoming=%s", used, incoming_bytes)
        raise HTTPException(
            status_code=507,
            detail="storage quota exceeded; free space with cleanup or raise ROADVISION_MAX_STORAGE_BYTES",
        )
