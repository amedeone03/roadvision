"""Manual retention cleanup for local uploads and job outputs.

Dry-run by default. Deletion is irreversible and only runs with --apply.

    python -m backend.cleanup
    python -m backend.cleanup --apply --retention-days 14

Never deletes queued/running jobs or inputs still referenced by those jobs.
Never touches evaluation datasets, model weights, or paths outside the managed
upload and job-output roots.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend import settings
from backend.db import connect, get_job, init_db
from backend.logging_config import configure_logging, get_logger
from backend.uploads import STORED_FILENAME

logger = get_logger("roadvision.cleanup")

PROTECTED_STATUSES = frozenset({"queued", "running"})
TERMINAL_STATUSES = frozenset({"completed", "failed"})


@dataclass
class CleanupPlan:
    job_ids: list[str] = field(default_factory=list)
    job_dirs: list[Path] = field(default_factory=list)
    upload_dirs: list[Path] = field(default_factory=list)
    skipped_active_jobs: list[str] = field(default_factory=list)
    skipped_active_uploads: list[str] = field(default_factory=list)


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _is_uuid_name(name: str) -> bool:
    try:
        uuid.UUID(name)
    except (TypeError, ValueError):
        return False
    return True


def _safe_child(root: Path, child: Path) -> Path | None:
    """Return resolved child if it stays strictly under root; else None."""

    try:
        root_resolved = root.resolve()
        child_resolved = child.resolve()
    except OSError:
        return None
    if child_resolved == root_resolved:
        return None
    try:
        child_resolved.relative_to(root_resolved)
    except ValueError:
        return None
    if child_resolved.is_symlink():
        return None
    return child_resolved


def _mtime_utc(path: Path) -> datetime | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def _cutoff(retention_days: int, *, now: datetime | None = None) -> datetime:
    current = now or datetime.now(timezone.utc)
    return current - timedelta(days=max(retention_days, 0))


def build_cleanup_plan(
    *,
    retention_days: int | None = None,
    now: datetime | None = None,
    upload_root: Path | None = None,
    job_output_root: Path | None = None,
    db_path: Path | None = None,
) -> CleanupPlan:
    days = settings.RETENTION_DAYS if retention_days is None else retention_days
    cutoff = _cutoff(days, now=now)
    uploads = Path(upload_root) if upload_root is not None else settings.UPLOAD_ROOT
    jobs_root = Path(job_output_root) if job_output_root is not None else settings.JOB_OUTPUT_ROOT
    plan = CleanupPlan()

    with connect(db_path) as connection:
        init_db(connection)
        rows = connection.execute("SELECT * FROM jobs").fetchall()
        jobs = [dict(row) for row in rows]

    protected_video_ids: set[str] = set()
    protected_job_ids: set[str] = set()
    video_refs: dict[str, list[str]] = {}

    for job in jobs:
        job_id = job["job_id"]
        video_id = job["video_id"]
        status = job["status"]
        video_refs.setdefault(video_id, []).append(job_id)
        if status in PROTECTED_STATUSES:
            protected_job_ids.add(job_id)
            protected_video_ids.add(video_id)
            plan.skipped_active_jobs.append(job_id)

    for job in jobs:
        job_id = job["job_id"]
        status = job["status"]
        if status not in TERMINAL_STATUSES:
            continue
        finished = _parse_iso(job.get("finished_at")) or _parse_iso(job.get("created_at"))
        if finished is None or finished > cutoff:
            continue
        if job_id in protected_job_ids:
            continue
        plan.job_ids.append(job_id)
        candidate = _safe_child(jobs_root, jobs_root / job_id)
        if candidate is not None and candidate.is_dir():
            plan.job_dirs.append(candidate)

    jobs_being_removed = set(plan.job_ids)

    # Upload directories (UUID only): never active inputs; remove orphans and
    # uploads that become unreferenced once expired terminal jobs are removed.
    if uploads.is_dir():
        for entry in uploads.iterdir():
            if not _is_uuid_name(entry.name):
                continue
            safe = _safe_child(uploads, entry)
            if safe is None or not safe.is_dir():
                continue
            if entry.name in protected_video_ids:
                plan.skipped_active_uploads.append(entry.name)
                continue

            referencing_jobs = video_refs.get(entry.name, [])
            retained_refs = [jid for jid in referencing_jobs if jid not in jobs_being_removed]
            if retained_refs:
                continue

            mtime = _mtime_utc(safe)
            only_expired_jobs = bool(referencing_jobs) and not retained_refs
            orphan_and_old = not referencing_jobs and mtime is not None and mtime <= cutoff
            if only_expired_jobs or orphan_and_old:
                plan.upload_dirs.append(safe)

    return plan


def apply_cleanup_plan(
    plan: CleanupPlan,
    *,
    db_path: Path | None = None,
) -> dict:
    deleted_jobs = 0
    deleted_job_dirs = 0
    deleted_uploads = 0

    # A finished job may have been queued again for packaging since planning.
    with connect(db_path) as connection:
        init_db(connection)
        active = {
            value
            for row in connection.execute(
                "SELECT job_id, video_id FROM jobs WHERE status IN ('queued', 'running')"
            )
            for value in row
        }

    for path in plan.job_dirs:
        if path.name in active:
            logger.warning("cleanup skipped active job_dir=%s", path.as_posix())
            continue
        try:
            shutil.rmtree(path)
            deleted_job_dirs += 1
            logger.info("cleanup deleted job_dir=%s", path.as_posix())
        except OSError as exc:
            logger.error("cleanup failed job_dir=%s error=%s", path.as_posix(), exc)

    for path in plan.upload_dirs:
        if path.name in active:
            logger.warning("cleanup skipped active upload_dir=%s", path.as_posix())
            continue
        try:
            shutil.rmtree(path)
            deleted_uploads += 1
            logger.info("cleanup deleted upload_dir=%s", path.as_posix())
        except OSError as exc:
            logger.error("cleanup failed upload_dir=%s error=%s", path.as_posix(), exc)

    if plan.job_ids:
        with connect(db_path) as connection:
            init_db(connection)
            for job_id in plan.job_ids:
                # Refuse to delete if status flipped to active since planning.
                job = get_job(connection, job_id)
                if job is None:
                    continue
                if job["status"] in PROTECTED_STATUSES:
                    logger.warning(
                        "cleanup skipped active job_id=%s status=%s",
                        job_id,
                        job["status"],
                    )
                    continue
                connection.execute("DELETE FROM jobs WHERE job_id = ? AND status IN ('completed', 'failed')", (job_id,))
                deleted_jobs += 1
            connection.commit()

    return {
        "deleted_jobs": deleted_jobs,
        "deleted_job_dirs": deleted_job_dirs,
        "deleted_uploads": deleted_uploads,
    }


def format_plan(plan: CleanupPlan, *, apply: bool) -> str:
    mode = "APPLY" if apply else "DRY-RUN"
    lines = [
        f"cleanup mode={mode}",
        f"jobs_to_remove={len(plan.job_ids)}",
        f"job_dirs_to_remove={len(plan.job_dirs)}",
        f"upload_dirs_to_remove={len(plan.upload_dirs)}",
        f"skipped_active_jobs={len(plan.skipped_active_jobs)}",
        f"skipped_active_uploads={len(plan.skipped_active_uploads)}",
    ]
    for job_id in plan.job_ids:
        lines.append(f"  job {job_id}")
    for path in plan.job_dirs:
        lines.append(f"  job_dir {path.as_posix()}")
    for path in plan.upload_dirs:
        lines.append(f"  upload_dir {path.as_posix()}")
    if not apply:
        lines.append("no files deleted (dry-run); pass --apply to delete irreversibly")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    parser = argparse.ArgumentParser(
        description=(
            "Remove old completed/failed job outputs and orphan uploads. "
            "Dry-run by default. Deletion with --apply is irreversible."
        )
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually delete files and job rows (irreversible)",
    )
    parser.add_argument(
        "--retention-days",
        type=int,
        default=None,
        help=f"Age threshold in days (default {settings.RETENTION_DAYS})",
    )
    args = parser.parse_args(argv)

    if args.retention_days is not None and args.retention_days < 0:
        print("error: --retention-days must be >= 0", file=sys.stderr)
        return 2

    plan = build_cleanup_plan(retention_days=args.retention_days)
    print(format_plan(plan, apply=args.apply))
    logger.info(
        "cleanup planned jobs=%s job_dirs=%s uploads=%s apply=%s",
        len(plan.job_ids),
        len(plan.job_dirs),
        len(plan.upload_dirs),
        args.apply,
    )

    if not args.apply:
        return 0

    result = apply_cleanup_plan(plan)
    print(
        "cleanup applied "
        f"deleted_jobs={result['deleted_jobs']} "
        f"deleted_job_dirs={result['deleted_job_dirs']} "
        f"deleted_uploads={result['deleted_uploads']}"
    )
    logger.info(
        "cleanup applied deleted_jobs=%s deleted_job_dirs=%s deleted_uploads=%s",
        result["deleted_jobs"],
        result["deleted_job_dirs"],
        result["deleted_uploads"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
