"""Storage retention cleanup checks. Never touches real user uploads."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend import cleanup as cleanup_module
from backend import settings
from backend.db import connect, get_job, init_db, insert_job, mark_completed, mark_failed
from backend.uploads import STORED_FILENAME


def _iso(days_ago: float) -> str:
    moment = datetime.now(timezone.utc) - timedelta(days=days_ago)
    return moment.replace(microsecond=0).isoformat()


def test_cleanup_dry_run_does_not_delete(tmp_path, monkeypatch):
    upload_root = tmp_path / "uploads"
    job_root = tmp_path / "jobs"
    api_data = tmp_path / "api"
    upload_root.mkdir()
    job_root.mkdir()
    api_data.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_root)
    monkeypatch.setattr(settings, "JOB_DB_PATH", api_data / "jobs.sqlite")
    monkeypatch.setattr(settings, "RETENTION_DAYS", 7)

    job_id = "11111111-1111-1111-1111-111111111111"
    video_id = "22222222-2222-2222-2222-222222222222"
    (upload_root / video_id).mkdir()
    (upload_root / video_id / STORED_FILENAME).write_bytes(b"video")
    (job_root / job_id).mkdir()
    (job_root / job_id / "annotated.mp4").write_bytes(b"ann")

    with connect() as connection:
        init_db(connection)
        insert_job(
            connection,
            job_id=job_id,
            video_id=video_id,
            output_dir=str(job_root / job_id),
            created_at=_iso(30),
        )
        mark_completed(
            connection,
            job_id,
            artifacts=["annotated.mp4"],
            finished_at=_iso(30),
        )

    plan = cleanup_module.build_cleanup_plan(retention_days=7)
    assert job_id in plan.job_ids
    assert any(path.name == job_id for path in plan.job_dirs)
    assert any(path.name == video_id for path in plan.upload_dirs)

    # Dry-run path through main: no deletions.
    assert cleanup_module.main([]) == 0
    assert (job_root / job_id / "annotated.mp4").is_file()
    assert (upload_root / video_id / STORED_FILENAME).is_file()
    with connect() as connection:
        assert get_job(connection, job_id) is not None


def test_cleanup_apply_removes_old_terminal_jobs(tmp_path, monkeypatch):
    upload_root = tmp_path / "uploads"
    job_root = tmp_path / "jobs"
    api_data = tmp_path / "api"
    upload_root.mkdir()
    job_root.mkdir()
    api_data.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_root)
    monkeypatch.setattr(settings, "JOB_DB_PATH", api_data / "jobs.sqlite")

    job_id = "33333333-3333-3333-3333-333333333333"
    video_id = "44444444-4444-4444-4444-444444444444"
    (upload_root / video_id).mkdir()
    (upload_root / video_id / STORED_FILENAME).write_bytes(b"video")
    (job_root / job_id).mkdir()
    (job_root / job_id / "events.csv").write_text("x", encoding="utf-8")

    with connect() as connection:
        init_db(connection)
        insert_job(
            connection,
            job_id=job_id,
            video_id=video_id,
            output_dir=str(job_root / job_id),
            created_at=_iso(40),
        )
        mark_failed(
            connection,
            job_id,
            error="old failure",
            finished_at=_iso(40),
            artifacts=["events.csv"],
        )

    plan = cleanup_module.build_cleanup_plan(retention_days=7)
    result = cleanup_module.apply_cleanup_plan(plan)
    assert result["deleted_jobs"] == 1
    assert result["deleted_job_dirs"] == 1
    assert result["deleted_uploads"] == 1
    assert not (job_root / job_id).exists()
    assert not (upload_root / video_id).exists()
    with connect() as connection:
        assert get_job(connection, job_id) is None


def test_cleanup_protects_active_jobs_and_uploads(tmp_path, monkeypatch):
    upload_root = tmp_path / "uploads"
    job_root = tmp_path / "jobs"
    api_data = tmp_path / "api"
    upload_root.mkdir()
    job_root.mkdir()
    api_data.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_root)
    monkeypatch.setattr(settings, "JOB_DB_PATH", api_data / "jobs.sqlite")

    active_job = "55555555-5555-5555-5555-555555555555"
    active_video = "66666666-6666-6666-6666-666666666666"
    old_job = "77777777-7777-7777-7777-777777777777"
    old_video = "88888888-8888-8888-8888-888888888888"

    for video_id in (active_video, old_video):
        (upload_root / video_id).mkdir()
        (upload_root / video_id / STORED_FILENAME).write_bytes(b"video")
    for job_id in (active_job, old_job):
        (job_root / job_id).mkdir()
        (job_root / job_id / "annotated.mp4").write_bytes(b"a")

    with connect() as connection:
        init_db(connection)
        insert_job(
            connection,
            job_id=active_job,
            video_id=active_video,
            output_dir=str(job_root / active_job),
            created_at=_iso(50),
        )
        # Leave active job queued (protected).
        insert_job(
            connection,
            job_id=old_job,
            video_id=old_video,
            output_dir=str(job_root / old_job),
            created_at=_iso(50),
        )
        mark_completed(
            connection,
            old_job,
            artifacts=["annotated.mp4"],
            finished_at=_iso(50),
        )

    plan = cleanup_module.build_cleanup_plan(retention_days=7)
    assert active_job in plan.skipped_active_jobs
    assert active_job not in plan.job_ids
    assert old_job in plan.job_ids
    assert active_video in plan.skipped_active_uploads
    assert not any(path.name == active_video for path in plan.upload_dirs)

    cleanup_module.apply_cleanup_plan(plan)
    assert (upload_root / active_video / STORED_FILENAME).is_file()
    assert (job_root / active_job / "annotated.mp4").is_file()
    assert not (job_root / old_job).exists()


def test_cleanup_rejects_symlink_escape(tmp_path, monkeypatch):
    upload_root = tmp_path / "uploads"
    job_root = tmp_path / "jobs"
    outside = tmp_path / "outside"
    upload_root.mkdir()
    job_root.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("keep", encoding="utf-8")
    link = upload_root / "99999999-9999-9999-9999-999999999999"
    link.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(settings, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_root)
    monkeypatch.setattr(settings, "JOB_DB_PATH", tmp_path / "api" / "jobs.sqlite")
    (tmp_path / "api").mkdir()

    with connect() as connection:
        init_db(connection)

    plan = cleanup_module.build_cleanup_plan(
        retention_days=0,
        now=datetime.now(timezone.utc) + timedelta(days=1),
    )
    assert plan.upload_dirs == []
    assert secret.read_text(encoding="utf-8") == "keep"
