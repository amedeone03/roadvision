"""Job list, packaging retries and downloads after failed packaging. No inference."""

from __future__ import annotations

import json
import uuid

import pytest
from fastapi.testclient import TestClient

from backend import cleanup, settings
from backend import worker as worker_module
from backend.db import (
    COMPLETED_ARTIFACTS,
    REQUIRED_ARTIFACTS,
    connect,
    get_job,
    init_db,
    insert_job,
    mark_completed,
    mark_failed,
)
from backend.main import app
from backend.package_playback import package_existing_job
from backend.uploads import ORIGINAL_NAME_FILENAME
from backend.video_packaging import PackagingError
from tests.auth_helpers import csrf_headers, login_client


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(settings, "JOB_DB_PATH", tmp_path / "jobs.sqlite")
    settings.UPLOAD_ROOT.mkdir()
    with TestClient(app) as test_client:
        login_client(test_client)
        yield test_client


@pytest.fixture
def no_inference(monkeypatch):
    def refuse(*_args):
        raise AssertionError("inference must not run")

    monkeypatch.setattr(worker_module, "run_roadvision", refuse)


def _package(output_dir, force=False):
    path = output_dir / "playback.mp4"
    path.write_bytes(b"h264")
    return path


def _add_job(*, created_at="2026-01-01T00:00:00+00:00", files=REQUIRED_ARTIFACTS) -> str:
    """Insert a queued job and write its analysis files."""

    job_id = str(uuid.uuid4())
    output_dir = settings.JOB_OUTPUT_ROOT / job_id
    output_dir.mkdir(parents=True)
    for name in files:
        content = json.dumps({"video": {"frames_processed": 7}}) if name.endswith(".json") else name
        (output_dir / name).write_text(content, encoding="utf-8")
    with connect() as connection:
        init_db(connection)
        insert_job(
            connection,
            job_id=job_id,
            video_id=str(uuid.uuid4()),
            output_dir=output_dir.as_posix(),
            created_at=created_at,
        )
    return job_id


def _failed_packaging_job(**kwargs) -> str:
    job_id = _add_job(**kwargs)
    with connect() as connection:
        mark_failed(
            connection,
            job_id,
            error="browser packaging failed: ffmpeg failed",
            artifacts=list(kwargs.get("files", REQUIRED_ARTIFACTS)),
        )
    return job_id


def _repackage(client, job_id):
    return client.post(f"/api/jobs/{job_id}/repackage", headers=csrf_headers(client))


def _poll():
    with connect() as connection:
        return worker_module.poll_once(connection)


def test_job_list_is_newest_first_and_limited(client):
    ids = [_add_job(created_at=f"2026-01-0{day}T00:00:00+00:00") for day in (2, 1, 3)]
    body = client.get("/api/jobs").json()
    assert [job["job_id"] for job in body["jobs"]] == [ids[2], ids[0], ids[1]]
    assert body["total"] == 3

    limited = client.get("/api/jobs?limit=1").json()
    assert [job["job_id"] for job in limited["jobs"]] == [ids[2]]
    assert limited["total"] == 3
    assert client.get("/api/jobs?limit=0").status_code == 422
    assert client.get("/api/jobs?limit=101").status_code == 422


def test_job_list_shows_filenames_without_paths(client, tmp_path):
    job_id = _add_job()
    _add_job(created_at="2025-01-01T00:00:00+00:00")
    video_id = client.get(f"/api/jobs/{job_id}").json()["video_id"]
    upload = settings.UPLOAD_ROOT / video_id
    upload.mkdir()
    (upload / ORIGINAL_NAME_FILENAME).write_text("commute.mp4", encoding="utf-8")

    response = client.get("/api/jobs")
    assert [job["filename"] for job in response.json()["jobs"]] == ["commute.mp4", None]
    assert str(tmp_path) not in response.text


def test_job_list_and_repackage_need_a_session_and_csrf(client):
    job_id = _failed_packaging_job()
    with TestClient(app) as signed_out:
        assert signed_out.get("/api/jobs").status_code == 401
        assert _repackage(signed_out, job_id).status_code == 401
    assert client.post(f"/api/jobs/{job_id}/repackage").status_code == 403


def test_retry_packages_without_inference_or_the_upload(client, no_inference, monkeypatch):
    job_id = _failed_packaging_job()
    monkeypatch.setattr(worker_module, "package_for_browser", _package)
    assert client.get(f"/api/jobs/{job_id}").json()["can_repackage"] is True

    response = _repackage(client, job_id)
    assert response.status_code == 202
    assert response.json()["status"] == "queued"
    assert response.json()["error"] is None
    assert _repackage(client, job_id).status_code == 409  # a second click

    assert not any(settings.UPLOAD_ROOT.iterdir())
    result = _poll()
    assert result["status"] == "completed"
    assert result["artifacts"] == list(COMPLETED_ARTIFACTS)

    body = client.get(f"/api/jobs/{job_id}").json()
    assert body["playback_available"] is True
    assert body["can_repackage"] is False
    assert _repackage(client, job_id).status_code == 409


def test_failed_retry_can_be_retried(client, no_inference, monkeypatch):
    job_id = _failed_packaging_job()

    def fail(*_args, **_kwargs):
        raise PackagingError("ffmpeg missing")

    for error in (fail, _package):
        monkeypatch.setattr(worker_module, "package_for_browser", error)
        assert _repackage(client, job_id).status_code == 202
        result = _poll()
    assert result["status"] == "completed"


def test_retry_interrupted_by_a_crash_can_be_retried(client, no_inference, monkeypatch):
    job_id = _failed_packaging_job()
    _repackage(client, job_id)
    with connect() as connection:
        worker_module.claim_next_job(connection)
        assert worker_module.recover_after_crash(connection) == 1
    assert client.get(f"/api/jobs/{job_id}").json()["can_repackage"] is True


def test_completed_job_without_playback_can_be_repackaged(client, no_inference, monkeypatch):
    job_id = _add_job()
    with connect() as connection:
        mark_completed(connection, job_id, artifacts=list(REQUIRED_ARTIFACTS))
    monkeypatch.setattr(worker_module, "package_for_browser", _package)
    assert _repackage(client, job_id).status_code == 202
    assert _poll()["status"] == "completed"


def test_retry_respects_the_active_job_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "MAX_ACTIVE_JOBS", 1)
    job_id = _failed_packaging_job()
    _add_job()
    assert _repackage(client, job_id).status_code == 503
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "failed"


def _break_metadata(output_dir):
    (output_dir / "metadata.json").write_text('{"video": ', encoding="utf-8")


def _remove_events(output_dir):
    (output_dir / "events.csv").unlink()


@pytest.mark.parametrize("damage", [_break_metadata, _remove_events])
def test_incomplete_analysis_cannot_be_repackaged_or_downloaded(client, damage):
    job_id = _failed_packaging_job()
    damage(settings.JOB_OUTPUT_ROOT / job_id)
    body = client.get(f"/api/jobs/{job_id}").json()
    assert body["can_repackage"] is False
    assert body["results_available"] is False
    assert _repackage(client, job_id).status_code == 409
    assert client.get(f"/api/jobs/{job_id}/artifacts/observations.csv").status_code == 409


def test_failed_inference_stays_unavailable(client):
    job_id = _add_job()
    with connect() as connection:
        mark_failed(connection, job_id, error="roadvision exited with code 1")
    assert _repackage(client, job_id).status_code == 409
    assert client.get(f"/api/jobs/{job_id}/summary").status_code == 409


def test_unknown_and_invalid_jobs_cannot_be_repackaged(client):
    assert _repackage(client, str(uuid.uuid4())).status_code == 404
    assert _repackage(client, "not-a-uuid").status_code == 400


def test_results_download_after_failed_packaging(client):
    job_id = _failed_packaging_job()
    assert client.get(f"/api/jobs/{job_id}").json()["results_available"] is True
    for name in REQUIRED_ARTIFACTS:
        assert client.get(f"/api/jobs/{job_id}/artifacts/{name}").status_code == 200
    assert client.get(f"/api/jobs/{job_id}/artifacts/playback.mp4").status_code == 409
    assert client.get(f"/api/jobs/{job_id}/summary").json()["frames_processed"] == 7


def test_command_line_packaging_completes_a_failed_job(client, monkeypatch):
    job_id = _failed_packaging_job()
    monkeypatch.setattr("backend.package_playback.package_for_browser", _package)
    assert package_existing_job(job_id)["status"] == "packaged"
    with connect() as connection:
        job = get_job(connection, job_id)
    assert job["status"] == "completed"
    assert job["error"] is None

    unfinished = _add_job()
    with pytest.raises(ValueError, match="not completed"):
        package_existing_job(unfinished)


def test_cleanup_keeps_a_job_queued_again_after_planning(client):
    job_id = _failed_packaging_job()
    video_id = client.get(f"/api/jobs/{job_id}").json()["video_id"]
    (settings.UPLOAD_ROOT / video_id).mkdir()
    plan = cleanup.build_cleanup_plan(retention_days=0)
    assert plan.job_ids == [job_id]
    assert len(plan.upload_dirs) == 1

    assert _repackage(client, job_id).status_code == 202
    result = cleanup.apply_cleanup_plan(plan)
    assert result == {"deleted_jobs": 0, "deleted_job_dirs": 0, "deleted_uploads": 0}
    assert (settings.JOB_OUTPUT_ROOT / job_id / "annotated.mp4").is_file()
