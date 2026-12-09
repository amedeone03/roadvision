"""Separate worker process that runs RoadVision jobs from the SQLite queue.

Start with:

    python -m backend.worker

Only one worker should run against a given job database. On startup the worker
takes a PID lock. If a previous worker died while a job was marked running,
those jobs are marked failed before polling resumes.

Browser playback packaging is required for new jobs: after RoadVision writes
the four analysis artifacts, the worker must produce playback.mp4 (H.264) before
marking the job completed. Packaging failures preserve the original artifacts,
delete incomplete playback files, and mark the job failed.
"""

from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from backend import settings
from backend.db import (
    COMPLETED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    claim_next_job,
    connect,
    fail_abandoned_running_jobs,
    init_db,
    mark_completed,
    mark_failed,
)
from backend.uploads import STORED_FILENAME
from backend.video_packaging import PackagingError, package_for_browser

_lock_held = False


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_worker_lock(lock_path: Path | None = None) -> None:
    """Refuse to start when another live worker already holds the lock."""

    global _lock_held
    path = Path(lock_path) if lock_path is not None else settings.WORKER_LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    if path.is_file():
        raw = path.read_text(encoding="utf-8").strip()
        try:
            existing_pid = int(raw)
        except ValueError:
            existing_pid = -1
        if _pid_is_alive(existing_pid) and existing_pid != os.getpid():
            raise RuntimeError(
                f"another worker is already running (pid {existing_pid}); "
                "stop it before starting a second worker"
            )
        path.unlink(missing_ok=True)

    path.write_text(str(os.getpid()), encoding="utf-8")
    _lock_held = True


def release_worker_lock(lock_path: Path | None = None) -> None:
    global _lock_held
    path = Path(lock_path) if lock_path is not None else settings.WORKER_LOCK_PATH
    if not _lock_held:
        return
    if path.is_file():
        raw = path.read_text(encoding="utf-8").strip()
        if raw == str(os.getpid()):
            path.unlink(missing_ok=True)
    _lock_held = False


def sanitize_error(message: str, *, limit: int = 500) -> str:
    text = " ".join(str(message).split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text or "processing failed"


def build_roadvision_command(input_path: Path, output_dir: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "roadvision",
        "run",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
    ]
    if settings.WORKER_DEVICE:
        command.extend(["--device", settings.WORKER_DEVICE])
    return command


def list_present_artifacts(output_dir: Path) -> list[str]:
    return [name for name in REQUIRED_ARTIFACTS if (output_dir / name).is_file()]


def run_roadvision(input_path: Path, output_dir: Path) -> None:
    """Run the RoadVision CLI. Raises RuntimeError on failure or timeout."""

    output_dir.mkdir(parents=True, exist_ok=True)
    command = build_roadvision_command(input_path, output_dir)
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=settings.WORKER_JOB_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"processing timed out after {settings.WORKER_JOB_TIMEOUT_SECONDS} seconds"
        ) from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        raise RuntimeError(f"roadvision exited with code {completed.returncode}: {detail}")

    present = list_present_artifacts(output_dir)
    missing = [name for name in REQUIRED_ARTIFACTS if name not in present]
    if missing:
        raise RuntimeError(f"missing required artifacts: {', '.join(missing)}")


def process_claimed_job(connection, job: dict) -> dict:
    job_id = job["job_id"]
    video_id = job["video_id"]
    input_path = settings.UPLOAD_ROOT / video_id / STORED_FILENAME
    output_dir = settings.JOB_OUTPUT_ROOT / job_id

    if not input_path.is_file():
        return mark_failed(connection, job_id, error=sanitize_error("uploaded video is missing"))

    try:
        run_roadvision(input_path, output_dir)
    except Exception as exc:
        return mark_failed(connection, job_id, error=sanitize_error(str(exc)))

    analysis_artifacts = list_present_artifacts(output_dir)
    try:
        package_for_browser(output_dir)
    except PackagingError as exc:
        return mark_failed(
            connection,
            job_id,
            error=sanitize_error(f"browser packaging failed: {exc}"),
            artifacts=analysis_artifacts,
        )
    except Exception as exc:
        return mark_failed(
            connection,
            job_id,
            error=sanitize_error(f"browser packaging failed: {exc}"),
            artifacts=analysis_artifacts,
        )

    return mark_completed(connection, job_id, artifacts=list(COMPLETED_ARTIFACTS))


def recover_after_crash(connection) -> int:
    return fail_abandoned_running_jobs(connection)


def poll_once(connection) -> dict | None:
    job = claim_next_job(connection)
    if job is None:
        return None
    return process_claimed_job(connection, job)


def run_forever() -> None:
    acquire_worker_lock()
    atexit.register(release_worker_lock)

    def _handle_signal(signum, _frame):
        release_worker_lock()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    with connect() as connection:
        init_db(connection)
        recovered = recover_after_crash(connection)
        if recovered:
            print(f"marked {recovered} abandoned running job(s) as failed", flush=True)

        print("RoadVision worker ready", flush=True)
        while True:
            result = poll_once(connection)
            if result is None:
                time.sleep(settings.WORKER_POLL_SECONDS)


def main() -> None:
    try:
        run_forever()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
