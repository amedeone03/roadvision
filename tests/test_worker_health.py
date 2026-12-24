"""The worker's health check must notice a loop that stopped making progress."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from backend import settings, worker_health
from backend import worker as worker_module

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def health_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "WORKER_LOCK_PATH", tmp_path / "worker.lock")
    monkeypatch.setattr(settings, "FFMPEG_BIN", sys.executable)
    monkeypatch.setattr(settings, "FFPROBE_BIN", sys.executable)
    monkeypatch.setattr(worker_module, "_last_heartbeat", None)
    return tmp_path


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 15
    while not condition():
        assert time.monotonic() < deadline, "condition was not met in time"
        time.sleep(0.05)


def test_unhealthy_before_the_first_heartbeat(health_env):
    assert worker_health.find_problem() == "the worker is not running"
    assert worker_health.main() == 1


def test_healthy_after_a_heartbeat(health_env):
    worker_module.beat()
    assert worker_health.main() == 0


def test_missing_ffmpeg_is_unhealthy(health_env, monkeypatch):
    worker_module.beat()
    monkeypatch.setattr(settings, "FFMPEG_BIN", "no-such-ffmpeg")
    assert "no-such-ffmpeg" in worker_health.find_problem()


def test_heartbeat_continues_while_a_command_runs(health_env, monkeypatch):
    monkeypatch.setattr(worker_module, "HEARTBEAT_SECONDS", 0.0)
    command = [sys.executable, "-c", "import time; time.sleep(1)"]
    started = time.time()
    worker_module.run_stoppable(command, capture_output=True, text=True, timeout=10, check=True)
    assert worker_health.heartbeat_path().stat().st_mtime > started + 0.5


def test_stalled_worker_becomes_unhealthy_and_recovers(health_env, monkeypatch):
    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT),
        "ROADVISION_API_DATA_DIR": str(health_env),
        "ROADVISION_WORKER_POLL_SECONDS": "0.1",
    }
    code = "from backend import worker; worker.HEARTBEAT_SECONDS = 0.1; worker.run_forever()"
    worker = subprocess.Popen(
        [sys.executable, "-c", code],
        env=env,
        cwd=health_env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    monkeypatch.setattr(worker_health, "STALLED_AFTER_SECONDS", 1.0)
    try:
        _wait_for(lambda: worker_health.find_problem() is None)
        worker.send_signal(signal.SIGSTOP)
        _wait_for(lambda: "has not responded" in (worker_health.find_problem() or ""))
        worker.send_signal(signal.SIGCONT)
        _wait_for(lambda: worker_health.find_problem() is None)
        worker.terminate()
        assert worker.wait(timeout=15) == 0
        assert not worker_health.heartbeat_path().exists()
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
