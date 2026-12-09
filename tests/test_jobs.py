"""Processing-job API and worker checks. No YOLO inference."""

from __future__ import annotations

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
    fail_abandoned_running_jobs,
    get_job,
    init_db,
    insert_job,
)
from backend.video_packaging import PackagingError
from backend.main import app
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
    monkeypatch.setattr(settings, "WORKER_JOB_TIMEOUT_SECONDS", 5)
    monkeypatch.setattr(settings, "WORKER_DEVICE", "")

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
    video_id = response.json()["video_id"]
    assert (api_env["upload_root"] / video_id / STORED_FILENAME).is_file()
    return video_id


def _write_required_artifacts(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_ARTIFACTS:
        (directory / name).write_text(f"placeholder {name}", encoding="utf-8")


def test_create_job_for_uploaded_video(api_env, tmp_path):
    video_id = _upload_video(api_env, tmp_path)
    response = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client))
    assert response.status_code == 202
    body = response.json()
    assert body["video_id"] == video_id
    assert body["status"] == "queued"
    assert body["created_at"]
    assert "job_id" in body


def test_invalid_and_unknown_video_ids_are_rejected(api_env):
    login_client(client)
    invalid = client.post(
        "/api/jobs",
        json={"video_id": "not-a-uuid"},
        headers=csrf_headers(client),
    )
    assert invalid.status_code == 400

    missing = client.post(
        "/api/jobs",
        json={"video_id": "11111111-1111-1111-1111-111111111111"},
        headers=csrf_headers(client),
    )
    assert missing.status_code == 404


def test_get_job_status_and_unknown_job(api_env, tmp_path):
    video_id = _upload_video(api_env, tmp_path)
    created = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client))
    job_id = created.json()["job_id"]

    response = client.get(f"/api/jobs/{job_id}")
    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == job_id
    assert body["status"] == "queued"
    assert body["artifacts"] == []
    assert body["started_at"] is None
    assert body["error"] is None

    assert client.get("/api/jobs/not-a-uuid").status_code == 400
    assert client.get("/api/jobs/22222222-2222-2222-2222-222222222222").status_code == 404


def test_sqlite_persistence_across_connections(api_env):
    job_id = "33333333-3333-3333-3333-333333333333"
    with connect() as connection:
        insert_job(
            connection,
            job_id=job_id,
            video_id="44444444-4444-4444-4444-444444444444",
            output_dir="runs/jobs/example",
            created_at="2026-01-01T00:00:00+00:00",
        )

    with connect() as connection:
        job = get_job(connection, job_id)
    assert job is not None
    assert job["status"] == "queued"
    assert job["output_dir"] == "runs/jobs/example"


def test_claim_next_job_is_atomic(api_env):
    with connect() as connection:
        insert_job(
            connection,
            job_id="55555555-5555-5555-5555-555555555555",
            video_id="66666666-6666-6666-6666-666666666666",
            output_dir="runs/jobs/a",
            created_at="2026-01-01T00:00:01+00:00",
        )
        insert_job(
            connection,
            job_id="77777777-7777-7777-7777-777777777777",
            video_id="88888888-8888-8888-8888-888888888888",
            output_dir="runs/jobs/b",
            created_at="2026-01-01T00:00:02+00:00",
        )

        first = claim_next_job(connection, started_at="2026-01-01T00:01:00+00:00")
        second = claim_next_job(connection, started_at="2026-01-01T00:01:01+00:00")
        third = claim_next_job(connection)

    assert first["job_id"] == "55555555-5555-5555-5555-555555555555"
    assert first["status"] == "running"
    assert second["job_id"] == "77777777-7777-7777-7777-777777777777"
    assert third is None


def test_worker_success_with_mocked_subprocess(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    created = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()
    job_id = created["job_id"]

    def fake_roadvision(input_path, output_dir):
        _write_required_artifacts(output_dir)

    def fake_package(output_dir, force=False):
        path = output_dir / "playback.mp4"
        path.write_bytes(b"h264")
        return path

    monkeypatch.setattr(worker_module, "run_roadvision", fake_roadvision)
    monkeypatch.setattr(worker_module, "package_for_browser", fake_package)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["status"] == "completed"
    assert result["job_id"] == job_id
    assert result["artifacts"] == list(COMPLETED_ARTIFACTS)

    status = client.get(f"/api/jobs/{job_id}").json()
    assert status["status"] == "completed"
    assert status["artifacts"] == list(COMPLETED_ARTIFACTS)
    assert status["error"] is None
    assert status["playback_available"] is True
    for name in COMPLETED_ARTIFACTS:
        assert (api_env["job_output"] / job_id / name).is_file()


def test_worker_packaging_failure_preserves_analysis_artifacts(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    def fake_roadvision(input_path, output_dir):
        _write_required_artifacts(output_dir)

    monkeypatch.setattr(worker_module, "run_roadvision", fake_roadvision)
    monkeypatch.setattr(
        worker_module,
        "package_for_browser",
        lambda *args, **kwargs: (_ for _ in ()).throw(PackagingError("ffmpeg missing")),
    )

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["status"] == "failed"
    assert "browser packaging failed" in result["error"]
    assert result["artifacts"] == list(REQUIRED_ARTIFACTS)
    for name in REQUIRED_ARTIFACTS:
        assert (api_env["job_output"] / job_id / name).is_file()
    assert not (api_env["job_output"] / job_id / "playback.mp4").exists()


def test_worker_failure_marks_job_failed(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    def fake_roadvision(input_path, output_dir):
        raise RuntimeError("roadvision exited with code 2: model weights missing")

    monkeypatch.setattr(worker_module, "run_roadvision", fake_roadvision)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["status"] == "failed"
    assert "code 2" in result["error"]
    assert "model weights missing" in result["error"]
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "failed"


def test_worker_timeout_marks_job_failed(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    def fake_roadvision(input_path, output_dir):
        raise RuntimeError("processing timed out after 5 seconds")

    monkeypatch.setattr(worker_module, "run_roadvision", fake_roadvision)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["job_id"] == job_id
    assert result["status"] == "failed"
    assert "timed out" in result["error"]


def test_missing_artifacts_fail_the_job(api_env, tmp_path, monkeypatch):
    video_id = _upload_video(api_env, tmp_path)
    job_id = client.post("/api/jobs", json={"video_id": video_id}, headers=csrf_headers(client)).json()["job_id"]

    def fake_roadvision(input_path, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "annotated.mp4").write_text("partial", encoding="utf-8")
        raise RuntimeError("missing required artifacts: observations.csv, events.csv, metadata.json")

    monkeypatch.setattr(worker_module, "run_roadvision", fake_roadvision)

    with connect() as connection:
        result = worker_module.poll_once(connection)

    assert result["job_id"] == job_id
    assert result["status"] == "failed"
    assert "missing required artifacts" in result["error"]


def test_recovery_fails_abandoned_running_jobs(api_env):
    job_id = "99999999-9999-9999-9999-999999999999"
    output_dir = api_env["job_output"] / job_id
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "annotated.mp4").write_bytes(b"partial")
    (output_dir / "events.csv").write_text("e", encoding="utf-8")

    with connect() as connection:
        insert_job(
            connection,
            job_id=job_id,
            video_id="aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa",
            output_dir=str(output_dir),
        )
        claim_next_job(connection, started_at="2026-01-01T00:00:00+00:00")
        count = fail_abandoned_running_jobs(
            connection,
            error="worker interrupted before completion",
            finished_at="2026-01-01T00:05:00+00:00",
            job_output_root=api_env["job_output"],
        )
        job = get_job(connection, job_id)

    assert count == 1
    assert job["status"] == "failed"
    assert job["error"] == "worker interrupted before completion"
    assert "annotated.mp4" in job["artifacts"]
    assert "events.csv" in job["artifacts"]
    assert job["status"] != "completed"


def test_worker_lock_rejects_a_second_live_worker(api_env):
    worker_module.acquire_worker_lock()
    try:
        # Simulate a second process by clearing the in-process held flag while
        # keeping the flock open on the first fd.
        held_fd = worker_module._lock_fd
        worker_module._lock_held = False
        worker_module._lock_fd = None
        with pytest.raises(RuntimeError, match="another worker"):
            worker_module.acquire_worker_lock()
        worker_module._lock_fd = held_fd
        worker_module._lock_held = True
    finally:
        worker_module.release_worker_lock()


def test_health_still_works_with_job_routes(api_env):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
