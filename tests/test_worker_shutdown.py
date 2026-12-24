"""Stopping the worker must stop its children, and failures must stay readable."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from backend import settings
from backend import worker as worker_module
from backend.db import REQUIRED_ARTIFACTS, connect, get_job, init_db, insert_job
from backend.uploads import STORED_FILENAME

REPO_ROOT = Path(__file__).resolve().parents[1]

# Runs the real worker loop with a stand-in for the RoadVision command.
DRIVER = """
import sys
from backend import worker
script = sys.argv[1]
worker.build_roadvision_command = lambda source, output: [
    sys.executable, script, str(output)
]
worker.run_forever()
"""

# Exits a moment after SIGTERM, so an early lock release is observable.
SLOW_ANALYSIS = """
import os, pathlib, signal, sys, time
def stop(signum, frame):
    time.sleep(0.5)
    raise SystemExit(1)
signal.signal(signal.SIGTERM, stop)
print("analysis started", flush=True)
pathlib.Path({pid_file!r}).write_text(str(os.getpid()))
time.sleep(60)
"""

QUICK_ANALYSIS = f"""
import pathlib, sys
for name in {REQUIRED_ARTIFACTS!r}:
    (pathlib.Path(sys.argv[1]) / name).write_text("data")
"""


@pytest.fixture
def worker_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(settings, "API_DATA_DIR", tmp_path / "api")
    monkeypatch.setattr(settings, "JOB_DB_PATH", tmp_path / "api" / "jobs.sqlite")
    monkeypatch.setattr(settings, "WORKER_LOCK_PATH", tmp_path / "api" / "worker.lock")
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", tmp_path / "jobs")
    return tmp_path


def _queue_job() -> str:
    job_id = str(uuid.uuid4())
    upload = settings.UPLOAD_ROOT / job_id
    upload.mkdir(parents=True)
    (upload / STORED_FILENAME).write_bytes(b"video")
    with connect() as connection:
        init_db(connection)
        insert_job(connection, job_id=job_id, video_id=job_id, output_dir="unused")
    return job_id


def _job(job_id: str) -> dict:
    with connect() as connection:
        return get_job(connection, job_id)


def _start_worker(root: Path, script: str, **extra: str) -> subprocess.Popen:
    script_path = root / "analysis.py"
    script_path.write_text(script, encoding="utf-8")
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "ROADVISION_UPLOAD_DIR": str(settings.UPLOAD_ROOT),
        "ROADVISION_API_DATA_DIR": str(settings.API_DATA_DIR),
        "ROADVISION_JOB_OUTPUT_DIR": str(settings.JOB_OUTPUT_ROOT),
        "ROADVISION_WORKER_POLL_SECONDS": "0.1",
        **extra,
    }
    return subprocess.Popen(
        [sys.executable, "-c", DRIVER, str(script_path)],
        env=env,
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _wait_for_pid(path: Path) -> int:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        text = path.read_text().strip() if path.is_file() else ""
        if text:
            return int(text)
        time.sleep(0.02)
    pytest.fail("the child process did not start")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_for_lock_release() -> None:
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        try:
            with settings.WORKER_LOCK_PATH.open() as handle:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except FileNotFoundError:
            return
        except BlockingIOError:
            time.sleep(0.02)
    pytest.fail("the worker lock was not released")


def _stop(worker: subprocess.Popen, *pids: int) -> None:
    if worker.poll() is None:
        worker.kill()
        worker.wait()
    for pid in pids:
        if _alive(pid):
            os.kill(pid, signal.SIGKILL)


@pytest.mark.parametrize("stop_signal", [signal.SIGTERM, signal.SIGINT])
def test_shutdown_stops_analysis_before_releasing_lock(worker_env, monkeypatch, stop_signal):
    job_id = _queue_job()
    pid_file = worker_env / "analysis.pid"
    worker = _start_worker(worker_env, SLOW_ANALYSIS.format(pid_file=str(pid_file)))
    child = None
    try:
        child = _wait_for_pid(pid_file)
        worker.send_signal(stop_signal)
        _wait_for_lock_release()
        assert not _alive(child), "the lock was released while analysis was running"
        assert worker.wait(timeout=10) == 0
    finally:
        _stop(worker, *([child] if child else []))

    job = _job(job_id)
    assert job["status"] == "failed"
    assert job["error"] == worker_module.SHUTDOWN_ERROR

    # A restarted worker takes the next job.
    next_id = _queue_job()
    script = worker_env / "quick.py"
    script.write_text(QUICK_ANALYSIS, encoding="utf-8")
    monkeypatch.setattr(
        worker_module,
        "build_roadvision_command",
        lambda source, output: [sys.executable, str(script), str(output)],
    )
    monkeypatch.setattr(worker_module, "package_for_browser", lambda output_dir: None)
    worker_module.acquire_worker_lock()
    try:
        with connect() as connection:
            assert worker_module.recover_after_crash(connection) == 0
            assert worker_module.poll_once(connection)["job_id"] == next_id
    finally:
        worker_module.release_worker_lock()
    assert _job(next_id)["status"] == "completed"


def test_shutdown_kills_analysis_that_ignores_sigterm(worker_env):
    job_id = _queue_job()
    pid_file = worker_env / "analysis.pid"
    script = SLOW_ANALYSIS.format(pid_file=str(pid_file)).replace(
        "signal.signal(signal.SIGTERM, stop)",
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)",
    )
    worker = _start_worker(worker_env, script)
    child = None
    try:
        child = _wait_for_pid(pid_file)
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=10) == 0
        assert not _alive(child)
    finally:
        _stop(worker, *([child] if child else []))
    assert _job(job_id)["error"] == worker_module.SHUTDOWN_ERROR


def test_shutdown_stops_packaging(worker_env):
    job_id = _queue_job()
    pid_file = worker_env / "ffmpeg.pid"
    ffmpeg = worker_env / "fake-ffmpeg"
    ffmpeg.write_text(
        "#!/bin/sh\n"
        'for last; do :; done\necho partial > "$last"\n'
        f"echo $$ > '{pid_file}'\nexec sleep 60\n",
        encoding="utf-8",
    )
    ffmpeg.chmod(0o755)
    worker = _start_worker(
        worker_env,
        QUICK_ANALYSIS,
        ROADVISION_FFMPEG_BIN=str(ffmpeg),
        ROADVISION_FFPROBE_BIN=str(ffmpeg),
    )
    child = None
    try:
        child = _wait_for_pid(pid_file)
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=10) == 0
        assert not _alive(child)
    finally:
        _stop(worker, *([child] if child else []))

    job = _job(job_id)
    assert job["status"] == "failed"
    assert job["artifacts"] == list(REQUIRED_ARTIFACTS)
    assert not (settings.JOB_OUTPUT_ROOT / job_id / "playback.packaging.mp4").exists()


def test_idle_worker_stops_cleanly(worker_env):
    worker = _start_worker(worker_env, QUICK_ANALYSIS)
    try:
        deadline = time.monotonic() + 15
        while not settings.WORKER_LOCK_PATH.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.3)
        worker.send_signal(signal.SIGTERM)
        assert worker.wait(timeout=10) == 0
    finally:
        _stop(worker)
    assert not settings.WORKER_LOCK_PATH.exists()


def test_long_failure_keeps_final_error_and_full_log(worker_env, monkeypatch):
    job_id = _queue_job()
    script = (
        "import sys\n"
        "for i in range(200): print(f'Processed {i} frames', file=sys.stderr)\n"
        "print('error: the real reason', file=sys.stderr)\n"
        "raise SystemExit(1)\n"
    )
    monkeypatch.setattr(
        worker_module,
        "build_roadvision_command",
        lambda source, output: [sys.executable, "-c", script],
    )
    with connect() as connection:
        job = worker_module.poll_once(connection)

    assert job["status"] == "failed"
    assert job["error"].startswith("roadvision exited with code 1")
    assert job["error"].endswith("error: the real reason")
    assert len(job["error"]) <= 500
    log = (settings.JOB_OUTPUT_ROOT / job_id / worker_module.WORKER_LOG).read_text()
    assert "Processed 0 frames" in log
    assert "Processed 199 frames" in log


def test_packaging_failure_is_added_to_the_log(worker_env, monkeypatch):
    job_id = _queue_job()
    script = worker_env / "quick.py"
    script.write_text(QUICK_ANALYSIS, encoding="utf-8")
    monkeypatch.setattr(
        worker_module,
        "build_roadvision_command",
        lambda source, output: [sys.executable, str(script), str(output)],
    )

    def fail(output_dir):
        raise worker_module.PackagingError("banner " * 200 + "encoder exploded")

    monkeypatch.setattr(worker_module, "package_for_browser", fail)
    with connect() as connection:
        job = worker_module.poll_once(connection)

    assert job["error"].startswith("browser packaging failed")
    assert job["error"].endswith("encoder exploded")
    log = (settings.JOB_OUTPUT_ROOT / job_id / worker_module.WORKER_LOG).read_text()
    assert log.count("banner") == 200


def test_completed_job_records_stage_timings(worker_env, monkeypatch, caplog):
    caplog.set_level("INFO", logger="roadvision.worker")
    def analyze(_source, output_dir):
        output_dir.mkdir(parents=True)
        for name in REQUIRED_ARTIFACTS:
            (output_dir / name).write_text("data")

    monkeypatch.setattr(worker_module, "run_roadvision", analyze)
    monkeypatch.setattr(worker_module, "package_for_browser", lambda output_dir: None)
    before = time.time()
    job_id = _queue_job()
    with connect() as connection:
        assert worker_module.poll_once(connection)["status"] == "completed"
    path = settings.JOB_OUTPUT_ROOT / job_id / worker_module.TIMINGS_FILE
    timings = json.loads(path.read_text(encoding="utf-8"))
    assert before - 1 <= timings["claimed_at"] <= time.time() + 1
    assert timings["analysis_seconds"] >= 0
    assert timings["packaging_seconds"] >= 0
    for stage in ("analysis", "packaging"):
        seconds = timings[f"{stage}_seconds"]
        assert f"job_id={job_id} stage={stage} seconds={seconds:.3f}" in caplog.text


def test_unwritable_timings_do_not_fail_the_job(worker_env, monkeypatch):
    def analyze(_source, output_dir):
        (output_dir / worker_module.TIMINGS_FILE).mkdir(parents=True)

    monkeypatch.setattr(worker_module, "run_roadvision", analyze)
    monkeypatch.setattr(worker_module, "package_for_browser", lambda output_dir: None)
    job_id = _queue_job()
    with connect() as connection:
        worker_module.poll_once(connection)
    assert _job(job_id)["status"] == "completed"
