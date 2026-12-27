"""Separate worker process that runs RoadVision jobs from the SQLite queue.

Start with:

    python -m backend.worker

Only one worker should run against a given job database. On startup the worker
takes an exclusive flock on the lock file (PID text is informational). If a
previous worker died while a job was marked running, those jobs are marked
failed before polling resumes — only after the lock is held, so an active
worker cannot have its jobs failed by a second process.

Browser playback packaging is required for new jobs: after RoadVision writes
the four analysis artifacts, the worker must produce playback.mp4 (H.264) before
marking the job completed. Packaging failures preserve the original artifacts,
delete incomplete playback files, and mark the job failed.

On SIGTERM or SIGINT the worker stops its active subprocess, marks the job
failed, and only then releases the lock. Subprocess output is kept in worker.log
and stage durations in timings.json, both in the job folder; the API serves neither.

There is no automatic retry of expensive inference; failed jobs stay failed until
the user retries packaging. A claimed job that already lists all four analysis
artifacts is such a retry: the worker only packages it.
"""

from __future__ import annotations

import atexit
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from backend import settings, video_packaging
from backend.db import (
    COMPLETED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    claim_next_job,
    connect,
    fail_abandoned_running_jobs,
    has_recorded_analysis,
    init_db,
    mark_completed,
    mark_failed,
)
from backend.logging_config import configure_logging, get_logger
from backend.uploads import STORED_FILENAME
from backend.video_packaging import PackagingError, can_encode_h264, package_for_browser
from backend.worker_health import HEARTBEAT_SECONDS, heartbeat_path

logger = get_logger("roadvision.worker")

WORKER_LOG = "worker.log"
TIMINGS_FILE = "timings.json"
SHUTDOWN_ERROR = "worker stopped before completion"
STOP_CHECK_SECONDS = 0.2
# Short, because runuser in the container kills the worker 2 seconds after SIGTERM.
SHUTDOWN_GRACE_SECONDS = 1.0

_lock_held = False
_lock_fd: int | None = None
_stop_requested = False
_last_heartbeat: float | None = None


class WorkerShutdown(Exception):
    """Raised after the active subprocess was stopped because the worker is stopping."""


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
    """Refuse to start when another worker already holds an exclusive flock.

    Using flock avoids false positives from PID reuse: a dead worker's PID may
    later belong to an unrelated process, but that process does not hold the
    lock. The PID written into the file is for operators only.
    """

    global _lock_held, _lock_fd
    path = Path(lock_path) if lock_path is not None else settings.WORKER_LOCK_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        existing = ""
        try:
            existing = os.read(fd, 64).decode("utf-8", errors="replace").strip()
        except OSError:
            existing = ""
        os.close(fd)
        detail = f"pid {existing}" if existing.isdigit() else "unknown holder"
        raise RuntimeError(
            f"another worker is already running ({detail}); "
            "stop it before starting a second worker"
        ) from exc

    os.ftruncate(fd, 0)
    os.lseek(fd, 0, os.SEEK_SET)
    os.write(fd, f"{os.getpid()}\n".encode("utf-8"))
    try:
        os.fsync(fd)
    except OSError:
        pass

    _lock_fd = fd
    _lock_held = True


def release_worker_lock(lock_path: Path | None = None) -> None:
    global _lock_held, _lock_fd
    path = Path(lock_path) if lock_path is not None else settings.WORKER_LOCK_PATH
    if not _lock_held:
        return

    fd = _lock_fd
    _lock_fd = None
    _lock_held = False
    if fd is None:
        return

    try:
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 64).decode("utf-8", errors="replace").strip()
        if raw == str(os.getpid()):
            os.ftruncate(fd, 0)
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass


def beat() -> None:
    """Tell the health check that the worker loop is alive."""

    global _last_heartbeat
    now = time.monotonic()
    if _last_heartbeat is not None and now - _last_heartbeat < HEARTBEAT_SECONDS:
        return
    _last_heartbeat = now
    try:
        heartbeat_path().touch()
    except OSError as exc:
        logger.warning("could not update the heartbeat: %s", exc)


def sanitize_error(message: str, *, limit: int = 500) -> str:
    text = " ".join(str(message).split())
    if len(text) > limit:
        # The actual reason is usually at the end of long subprocess output.
        head = limit // 5
        return f"{text[:head]} ... {text[-(limit - head - 5):]}"
    return text or "processing failed"


def build_roadvision_command(input_path: Path, output_dir: Path) -> list[str]:
    model, image_size = settings.DETECTORS[settings.DETECTOR]
    command = [
        sys.executable,
        "-m",
        "roadvision",
        "run",
        "--input",
        str(input_path),
        "--output",
        str(output_dir),
        "--model",
        model,
        "--image-size",
        str(image_size),
    ]
    if settings.WORKER_DEVICE:
        command.extend(["--device", settings.WORKER_DEVICE])
    # Encode once, in the format browsers play. Without a working FFmpeg the
    # analysis still finishes as mp4v, and packaging can be retried later.
    if can_encode_h264():
        command.extend(["--video-codec", "h264"])
    return command


def list_present_artifacts(output_dir: Path) -> list[str]:
    return [name for name in REQUIRED_ARTIFACTS if (output_dir / name).is_file()]


def _signal_process_group(process: subprocess.Popen, sig: signal.Signals) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        return
    except OSError:
        try:
            process.send_signal(sig)
        except OSError:
            return


def terminate_process_tree(process: subprocess.Popen, *, grace_seconds: float = 5.0) -> None:
    """Stop a RoadVision subprocess and its process group after timeout/shutdown."""

    if process.poll() is not None:
        return

    _signal_process_group(process, signal.SIGTERM)
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass

    _signal_process_group(process, signal.SIGKILL)
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        logger.warning("subprocess pid %s did not exit after SIGKILL", process.pid)


def _communicate(process: subprocess.Popen, command: list[str], timeout: float) -> tuple:
    """Wait for a subprocess; stop it on timeout or when the worker is stopping.

    The signal handler only sets a flag. Checking it here, instead of raising
    from the handler, leaves no moment where a started child could be missed.
    """

    deadline = time.monotonic() + timeout
    while True:
        beat()
        remaining = max(0.0, deadline - time.monotonic())
        try:
            return process.communicate(timeout=min(STOP_CHECK_SECONDS, remaining))
        except subprocess.TimeoutExpired:
            if not _stop_requested and time.monotonic() < deadline:
                continue
        grace = SHUTDOWN_GRACE_SECONDS if _stop_requested else 5.0
        terminate_process_tree(process, grace_seconds=grace)
        try:
            process.communicate(timeout=1)
        except (subprocess.TimeoutExpired, ValueError):
            pass
        if _stop_requested:
            raise WorkerShutdown(SHUTDOWN_ERROR)
        raise subprocess.TimeoutExpired(command, timeout)


def run_stoppable(command, *, capture_output, text, timeout, check):
    """Like subprocess.run, but a worker shutdown also stops the command."""

    if _stop_requested:
        raise WorkerShutdown(SHUTDOWN_ERROR)
    pipe = subprocess.PIPE if capture_output else None
    process = subprocess.Popen(
        command, stdout=pipe, stderr=pipe, text=text, start_new_session=True
    )
    stdout, stderr = _communicate(process, command, timeout)
    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if check:
        completed.check_returncode()
    return completed


def _append_log(output_dir: Path, message: str) -> None:
    try:
        with (output_dir / WORKER_LOG).open("a", encoding="utf-8") as log:
            log.write(f"\n[worker] {message}\n")
    except OSError as exc:
        logger.warning("could not write %s: %s", WORKER_LOG, exc)


def _record_timings(output_dir: Path, **values: float) -> None:
    """Merge values into timings.json. A failure here never fails the job."""

    path = output_dir / TIMINGS_FILE
    try:
        timings = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        timings.update({name: round(value, 6) for name, value in values.items()})
        path.write_text(json.dumps(timings, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, AttributeError) as exc:
        logger.warning("could not write %s: %s", TIMINGS_FILE, exc)


def _log_tail(log_path: Path, *, limit: int = 4000) -> str:
    with log_path.open("rb") as log:
        log.seek(max(0, log_path.stat().st_size - limit))
        return log.read().decode("utf-8", errors="replace").strip()


def run_roadvision(input_path: Path, output_dir: Path) -> None:
    """Run the RoadVision CLI, writing its output to worker.log.

    Raises RuntimeError on failure or timeout, WorkerShutdown when stopped.
    """

    if _stop_requested:
        raise WorkerShutdown(SHUTDOWN_ERROR)
    output_dir.mkdir(parents=True, exist_ok=True)
    command = build_roadvision_command(input_path, output_dir)
    log_path = output_dir / WORKER_LOG
    try:
        with log_path.open("wb") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                # Keep stdout and stderr in order, so the log ends with the error.
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
                start_new_session=True,
            )
    except OSError as exc:
        raise RuntimeError(f"could not start roadvision: {exc}") from exc

    try:
        _communicate(process, command, settings.WORKER_JOB_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"processing timed out after {settings.WORKER_JOB_TIMEOUT_SECONDS} seconds"
        ) from exc

    if process.returncode != 0:
        detail = _log_tail(log_path) or "no output"
        raise RuntimeError(f"roadvision exited with code {process.returncode}: {detail}")

    present = list_present_artifacts(output_dir)
    missing = [name for name in REQUIRED_ARTIFACTS if name not in present]
    if missing:
        raise RuntimeError(f"missing required artifacts: {', '.join(missing)}")


def process_claimed_job(connection, job: dict) -> dict:
    claimed_at = time.time()
    job_id = job["job_id"]
    video_id = job["video_id"]
    input_path = settings.UPLOAD_ROOT / video_id / STORED_FILENAME
    output_dir = settings.JOB_OUTPUT_ROOT / job_id

    if has_recorded_analysis(job):
        logger.info("packaging retry started job_id=%s", job_id)
        _append_log(output_dir, "retrying browser packaging")
        return _package_job(connection, job_id, output_dir)

    logger.info("processing started job_id=%s video_id=%s", job_id, video_id)

    if not input_path.is_file():
        logger.error("processing failed job_id=%s reason=missing_upload", job_id)
        return mark_failed(connection, job_id, error=sanitize_error("uploaded video is missing"))

    started = time.perf_counter()
    try:
        run_roadvision(input_path, output_dir)
    except WorkerShutdown:
        logger.warning("processing stopped job_id=%s reason=shutdown", job_id)
        return mark_failed(connection, job_id, error=SHUTDOWN_ERROR)
    except Exception as exc:
        logger.error("processing failed job_id=%s reason=%s", job_id, sanitize_error(str(exc)))
        return mark_failed(connection, job_id, error=sanitize_error(str(exc)))

    seconds = time.perf_counter() - started
    logger.info("stage finished job_id=%s stage=analysis seconds=%.3f", job_id, seconds)
    _record_timings(output_dir, claimed_at=claimed_at, analysis_seconds=seconds)
    return _package_job(connection, job_id, output_dir)


def _package_job(connection, job_id: str, output_dir: Path) -> dict:
    analysis_artifacts = list_present_artifacts(output_dir)
    started = time.perf_counter()
    try:
        package_for_browser(output_dir)
    except WorkerShutdown:
        logger.warning("packaging stopped job_id=%s reason=shutdown", job_id)
        return mark_failed(
            connection, job_id, error=SHUTDOWN_ERROR, artifacts=analysis_artifacts
        )
    except PackagingError as exc:
        _append_log(output_dir, f"browser packaging failed: {exc}")
        logger.error(
            "packaging failed job_id=%s reason=%s",
            job_id,
            sanitize_error(str(exc)),
        )
        return mark_failed(
            connection,
            job_id,
            error=sanitize_error(f"browser packaging failed: {exc}"),
            artifacts=analysis_artifacts,
        )
    except Exception as exc:
        _append_log(output_dir, f"browser packaging failed: {exc}")
        logger.error(
            "packaging failed job_id=%s reason=%s",
            job_id,
            sanitize_error(str(exc)),
        )
        return mark_failed(
            connection,
            job_id,
            error=sanitize_error(f"browser packaging failed: {exc}"),
            artifacts=analysis_artifacts,
        )

    seconds = time.perf_counter() - started
    logger.info("stage finished job_id=%s stage=packaging seconds=%.3f", job_id, seconds)
    _record_timings(output_dir, packaging_seconds=seconds)
    completed = mark_completed(connection, job_id, artifacts=list(COMPLETED_ARTIFACTS))
    logger.info("processing completed job_id=%s artifacts=%s", job_id, ",".join(COMPLETED_ARTIFACTS))
    return completed


def recover_after_crash(connection) -> int:
    """Fail leftover running jobs after this process holds the worker lock."""

    count = fail_abandoned_running_jobs(
        connection,
        error="worker interrupted before completion",
        job_output_root=settings.JOB_OUTPUT_ROOT,
    )
    if count:
        logger.warning("recovery marked %s abandoned running job(s) as failed", count)
    return count


def poll_once(connection) -> dict | None:
    job = claim_next_job(connection)
    if job is None:
        return None
    logger.info("job claimed job_id=%s video_id=%s", job["job_id"], job["video_id"])
    return process_claimed_job(connection, job)


def _request_stop(_signum, _frame) -> None:
    global _stop_requested
    _stop_requested = True


def _idle(seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while not _stop_requested and (remaining := deadline - time.monotonic()) > 0:
        beat()
        time.sleep(min(STOP_CHECK_SECONDS, remaining))


def run_forever() -> None:
    """Process jobs until SIGTERM or SIGINT."""

    configure_logging()
    acquire_worker_lock()
    atexit.register(release_worker_lock)
    signal.signal(signal.SIGINT, _request_stop)
    signal.signal(signal.SIGTERM, _request_stop)
    video_packaging.command_runner = run_stoppable

    try:
        with connect() as connection:
            init_db(connection)
            recover_after_crash(connection)
            logger.info("RoadVision worker ready")
            while not _stop_requested:
                beat()
                if poll_once(connection) is None:
                    _idle(settings.WORKER_POLL_SECONDS)
        logger.info("worker stopped")
    finally:
        heartbeat_path().unlink(missing_ok=True)
        release_worker_lock()


def main() -> None:
    try:
        run_forever()
    except RuntimeError as exc:
        configure_logging()
        logger.error("worker failed to start: %s", exc)
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
