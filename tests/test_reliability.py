"""End-to-end reliability checks with a fake RoadVision subprocess (no YOLO)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import settings
from backend import worker as worker_module
from backend.db import (
    COMPLETED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    claim_next_job,
    connect,
    get_job,
    init_db,
)
from backend.main import app
from backend.video_packaging import PackagingError
from backend.uploads import STORED_FILENAME
from tests.auth_helpers import csrf_headers, login_client

client = TestClient(app)


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    upload_root = tmp_path / "uploads"
    api_data = tmp_path / "api"
    job_output = tmp_path / "jobs"
    upload_root.mkdir()
    api_data.mkdir()
    job_output.mkdir()

    monkeypatch.setattr(settings, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(settings, "API_DATA_DIR", api_data)
    monkeypatch.setattr(settings, "JOB_DB_PATH", api_data / "jobs.sqlite")
    monkeypatch.setattr(settings, "WORKER_LOCK_PATH", api_data / "worker.lock")
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_output)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
    monkeypatch.setattr(settings, "UPLOAD_CHUNK_SIZE", 1024)
    monkeypatch.setattr(settings, "WORKER_JOB_TIMEOUT_SECONDS", 2)
    monkeypatch.setattr(settings, "WORKER_DEVICE", "")
    monkeypatch.setattr(settings, "RETENTION_DAYS", 14)

    with connect() as connection:
        init_db(connection)

    return {
        "upload_root": upload_root,
        "api_data": api_data,
        "job_output": job_output,
        "db_path": api_data / "jobs.sqlite",
    }


def _write_synthetic_mp4(path: Path, frames: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5.0,
        (64, 48),
    )
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()
    return path


def _upload_video(api_env, tmp_path) -> str:
    login_client(client)
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("clip.mp4", handle, "video/mp4")},
            headers=headers,
        )
    assert response.status_code == 201
    return response.json()["video_id"]


def _write_required_artifacts(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_ARTIFACTS:
        if name.endswith(".json"):
            (directory / name).write_text(
                json.dumps(
                    {
                        "video": {
                            "frames_processed": 3,
                            "width": 64,
                            "height": 48,
                            "fps": 5.0,
                        },
                        "counts": {
                            "observations": 1,
                            "episodes": 0,
                            "accepted_lane_frames": 2,
                        },
                        "timing": {"elapsed_seconds": 0.1, "frames_per_second": 30.0},
                        "model": {"path": "yolo11n.pt", "device": "cpu"},
                        "backend": {"name": "pytorch"},
                    }
                ),
                encoding="utf-8",
            )
        else:
            (directory / name).write_text(f"placeholder {name}", encoding="utf-8")


def test_upload_create_worker_completed_flow(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    created = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client))
    assert created.status_code == 202
    job_id = created.json()["job_id"]

    script = (
        "from pathlib import Path\n"
        "output = Path({output_dir!r})\n"
        "output.mkdir(parents=True, exist_ok=True)\n"
        "for name in ('annotated.mp4','observations.csv','events.csv','metadata.json'):\n"
        "    (output / name).write_text('ok', encoding='utf-8')\n"
    )

    def fake_command(input_path, output_dir):
        return [
            sys.executable,
            "-c",
            script.format(output_dir=output_dir.as_posix()),
        ]

    def fake_package(output_dir, force=False):
        path = output_dir / "playback.mp4"
        path.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        return path

    monkeypatch.setattr(worker_module, "build_roadvision_command", fake_command)
    monkeypatch.setattr(worker_module, "package_for_browser", fake_package)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["status"] == "completed"
    assert result["artifacts"] == list(COMPLETED_ARTIFACTS)
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "completed"
    assert status["playback_available"] is True
    for name in COMPLETED_ARTIFACTS:
        assert (api_env["job_output"] / job_id / name).is_file()


def test_worker_failure_does_not_complete(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    def fake_command(input_path, output_dir):
        return [sys.executable, "-c", "import sys; sys.exit(7)"]

    monkeypatch.setattr(worker_module, "build_roadvision_command", fake_command)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["status"] == "failed"
    assert "code 7" in result["error"]
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "failed"
    assert client.get(f"/api/jobs/{job_id}/artifacts/annotated.mp4").status_code == 409


def test_processing_timeout_terminates_child(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]
    marker = tmp_path / "child_marker.txt"
    monkeypatch.setattr(settings, "WORKER_JOB_TIMEOUT_SECONDS", 1)

    child_script = (
        "import os, time, pathlib\n"
        f"pathlib.Path({marker.as_posix()!r}).write_text(str(os.getpid()), encoding='utf-8')\n"
        "time.sleep(30)\n"
    )

    def fake_command(input_path, output_dir):
        return [sys.executable, "-c", child_script]

    monkeypatch.setattr(worker_module, "build_roadvision_command", fake_command)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["status"] == "failed"
    assert "timed out" in result["error"]
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "failed"

    # Child should be gone shortly after timeout cleanup.
    deadline = time.time() + 5
    while time.time() < deadline:
        if marker.is_file():
            pid = int(marker.read_text(encoding="utf-8").strip())
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        else:
            time.sleep(0.1)
    else:
        pytest.fail("timed-out child process was still alive")


def test_missing_artifacts_and_missing_playback(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    def partial_command(input_path, output_dir):
        return [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\n"
                f"Path({output_dir.as_posix()!r}).mkdir(parents=True, exist_ok=True)\n"
                f"Path({(output_dir / 'annotated.mp4').as_posix()!r}).write_text('x')\n"
            ),
        ]

    monkeypatch.setattr(worker_module, "build_roadvision_command", partial_command)
    with connect() as connection:
        result = worker_module.poll_once(connection)
    assert result["status"] == "failed"
    assert "missing required artifacts" in result["error"]

    # Separate case: analysis OK, packaging skipped → not completed / no playback advertise.
    video_id2 = _upload_video(api_env, tmp_path)
    job_id2 = client.post("/api/jobs", json={"video_id": video_id2}, headers=csrf_headers(client)).json()["job_id"]

    def full_command(input_path, output_dir):
        return [
            sys.executable,
            "-c",
            (
                "from pathlib import Path\n"
                f"out = Path({output_dir.as_posix()!r})\n"
                "out.mkdir(parents=True, exist_ok=True)\n"
                "for name in ('annotated.mp4','observations.csv','events.csv','metadata.json'):\n"
                "    (out / name).write_text('ok')\n"
            ),
        ]

    monkeypatch.setattr(worker_module, "build_roadvision_command", full_command)
    monkeypatch.setattr(
        worker_module,
        "package_for_browser",
        lambda *a, **k: (_ for _ in ()).throw(PackagingError("ffmpeg missing")),
    )
    with connect() as connection:
        result2 = worker_module.poll_once(connection)
    assert result2["status"] == "failed"
    status = client.get(f"/api/jobs/{job_id2}").json()
    assert status["playback_available"] is False
    assert client.get(f"/api/jobs/{job_id2}/artifacts/playback.mp4").status_code == 409


def test_job_persists_after_api_restart(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    created = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()
    job_id = created["job_id"]

    # New TestClient / reconnect still reads the same SQLite file.
    restarted = TestClient(app)
    login_client(restarted)
    status = restarted.get(f"/api/jobs/{job_id}")
    assert status.status_code == 200
    body = status.json()
    assert body["job_id"] == job_id
    assert body["status"] == "queued"
    assert body["video_id"] == video_id


def test_worker_recovery_after_lock_reacquire(api_env, tmp_path):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]
    output_dir = api_env["job_output"] / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "observations.csv").write_text("partial", encoding="utf-8")

    with connect() as connection:
        claim_next_job(connection)
        abandoned = get_job(connection, job_id)
    assert abandoned["status"] == "running"

    worker_module.acquire_worker_lock()
    try:
        with connect() as connection:
            recovered = worker_module.recover_after_crash(connection)
            job = get_job(connection, job_id)
    finally:
        worker_module.release_worker_lock()

    assert recovered == 1
    assert job["status"] == "failed"
    assert job["error"] == "worker interrupted before completion"
    assert "observations.csv" in job["artifacts"]


def test_artifact_access_restrictions(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    # Incomplete job cannot expose artifacts.
    assert client.get(f"/api/jobs/{job_id}/artifacts/annotated.mp4").status_code == 409

    def fake_roadvision(input_path, output_dir):
        _write_required_artifacts(output_dir)

    def fake_package(output_dir, force=False):
        path = output_dir / "playback.mp4"
        path.write_bytes(b"h264data")
        return path

    monkeypatch.setattr(worker_module, "run_roadvision", fake_roadvision)
    monkeypatch.setattr(worker_module, "package_for_browser", fake_package)
    with connect() as connection:
        worker_module.poll_once(connection)

    assert client.get(f"/api/jobs/{job_id}/artifacts/not-allowed.bin").status_code == 400
    assert client.get(f"/api/jobs/{job_id}/artifacts/../settings.py").status_code in {
        400,
        404,
    }
    assert client.get(f"/api/jobs/{job_id}/artifacts/playback.mp4").status_code == 200

    # Empty/corrupt listed artifact should 404.
    playback = api_env["job_output"] / job_id / "playback.mp4"
    playback.write_bytes(b"")
    assert client.get(f"/api/jobs/{job_id}/artifacts/playback.mp4").status_code == 404
    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["playback_available"] is False


def test_stale_pid_lock_file_does_not_block_flock(api_env):
    # A leftover PID text file without an active flock must not block startup.
    settings.WORKER_LOCK_PATH.write_text("1\n", encoding="utf-8")
    worker_module.acquire_worker_lock()
    try:
        assert worker_module._lock_held is True
        assert settings.WORKER_LOCK_PATH.read_text(encoding="utf-8").strip() == str(
            os.getpid()
        )
    finally:
        worker_module.release_worker_lock()


def test_terminate_process_tree_stops_sleeping_child(tmp_path):
    marker = tmp_path / "alive.txt"
    script = (
        "import os, time, pathlib\n"
        f"pathlib.Path({marker.as_posix()!r}).write_text(str(os.getpid()))\n"
        "time.sleep(60)\n"
    )
    process = worker_module.subprocess.Popen(
        [sys.executable, "-c", script],
        stdout=worker_module.subprocess.PIPE,
        stderr=worker_module.subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    deadline = time.time() + 5
    while time.time() < deadline and not marker.is_file():
        time.sleep(0.05)
    assert marker.is_file()
    pid = int(marker.read_text().strip())
    worker_module.terminate_process_tree(process, grace_seconds=2)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert process.poll() is not None
