"""Backfill packaging for completed jobs. No YOLO inference."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend import settings
from backend.db import (
    PLAYBACK_ARTIFACT,
    REQUIRED_ARTIFACTS,
    connect,
    get_job,
    init_db,
    insert_job,
    mark_completed,
)
from backend.package_playback import package_existing_job


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    api_data = tmp_path / "api"
    job_output = tmp_path / "jobs"
    api_data.mkdir()
    job_output.mkdir()
    monkeypatch.setattr(settings, "API_DATA_DIR", api_data)
    monkeypatch.setattr(settings, "JOB_DB_PATH", api_data / "jobs.sqlite")
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_output)
    with connect() as connection:
        init_db(connection)
    return {"job_output": job_output}


def test_package_existing_completed_job(api_env, monkeypatch):
    job_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
    output_dir = api_env["job_output"] / job_id
    output_dir.mkdir()
    for name in REQUIRED_ARTIFACTS:
        (output_dir / name).write_text(name, encoding="utf-8")

    with connect() as connection:
        insert_job(
            connection,
            job_id=job_id,
            video_id="bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb",
            output_dir=str(output_dir.as_posix()),
        )
        mark_completed(connection, job_id, artifacts=list(REQUIRED_ARTIFACTS))

    def fake_package(directory: Path, force: bool = False):
        path = directory / PLAYBACK_ARTIFACT
        path.write_bytes(b"h264")
        return path

    monkeypatch.setattr(
        "backend.package_playback.package_for_browser",
        fake_package,
    )
    monkeypatch.setattr(
        "backend.package_playback.is_valid_playback",
        lambda path: False,
    )

    result = package_existing_job(job_id)
    assert result["status"] == "packaged"
    assert (output_dir / PLAYBACK_ARTIFACT).is_file()
    with connect() as connection:
        job = get_job(connection, job_id)
    assert job["status"] == "completed"
    assert PLAYBACK_ARTIFACT in job["artifacts"]
    assert job["finished_at"]  # provenance timestamps remain set


def test_package_existing_skips_valid_playback(api_env, monkeypatch):
    job_id = "cccccccc-cccc-cccc-cccc-cccccccccccc"
    output_dir = api_env["job_output"] / job_id
    output_dir.mkdir()
    for name in REQUIRED_ARTIFACTS:
        (output_dir / name).write_text(name, encoding="utf-8")
    (output_dir / PLAYBACK_ARTIFACT).write_bytes(b"good")

    with connect() as connection:
        insert_job(
            connection,
            job_id=job_id,
            video_id="dddddddd-dddd-dddd-dddd-dddddddddddd",
            output_dir=str(output_dir.as_posix()),
        )
        mark_completed(
            connection,
            job_id,
            artifacts=[*REQUIRED_ARTIFACTS, PLAYBACK_ARTIFACT],
        )

    called = {"package": False}

    def fake_package(*args, **kwargs):
        called["package"] = True
        raise AssertionError("should not rebuild")

    monkeypatch.setattr("backend.package_playback.package_for_browser", fake_package)
    monkeypatch.setattr(
        "backend.package_playback.is_valid_playback",
        lambda path: True,
    )

    result = package_existing_job(job_id)
    assert result["status"] == "already_valid"
    assert called["package"] is False
