"""Generate playback.mp4 for a finished analysis without re-running inference.

Works for completed jobs and for failed jobs whose analysis files are complete.
A failed job becomes completed.

Usage:

    python -m backend.package_playback <job_id>
"""

from __future__ import annotations

import argparse
import sys

from backend.db import (
    COMPLETED_ARTIFACTS,
    PLAYBACK_ARTIFACT,
    REQUIRED_ARTIFACTS,
    connect,
    get_job,
    init_db,
    mark_completed,
    update_artifacts,
)
from backend.jobs import has_complete_analysis, is_uuid, job_output_dir
from backend.video_packaging import PackagingError, is_valid_playback, package_for_browser


def package_existing_job(job_id: str, *, force: bool = False) -> dict:
    if not is_uuid(job_id):
        raise ValueError("invalid job_id")

    with connect() as connection:
        init_db(connection)
        job = get_job(connection, job_id)
        if job is None:
            raise ValueError("unknown job_id")
        repairing = job["status"] == "failed" and has_complete_analysis(job)
        if job["status"] != "completed" and not repairing:
            raise ValueError("job is not completed and has no complete analysis")

        output_dir = job_output_dir(job_id)
        annotated = output_dir / "annotated.mp4"
        if not annotated.is_file():
            raise ValueError("annotated.mp4 is missing for this job")

        playback = output_dir / PLAYBACK_ARTIFACT
        if not repairing and not force and is_valid_playback(playback):
            current = list(job.get("artifacts") or [])
            if PLAYBACK_ARTIFACT not in current:
                updated = update_artifacts(
                    connection,
                    job_id,
                    artifacts=list(COMPLETED_ARTIFACTS),
                )
                return {
                    "job_id": job_id,
                    "status": "already_valid",
                    "playback": str(playback.as_posix()),
                    "artifacts": updated["artifacts"] if updated else current,
                }
            return {
                "job_id": job_id,
                "status": "already_valid",
                "playback": str(playback.as_posix()),
                "artifacts": current,
            }

        package_for_browser(output_dir, force=force)
        # Keep the four analysis artifacts plus playback; do not rewrite timestamps.
        present = [name for name in REQUIRED_ARTIFACTS if (output_dir / name).is_file()]
        artifacts = present + [PLAYBACK_ARTIFACT]
        if repairing:
            updated = mark_completed(connection, job_id, artifacts=artifacts)
        else:
            updated = update_artifacts(connection, job_id, artifacts=artifacts)
        return {
            "job_id": job_id,
            "status": "packaged",
            "playback": str((output_dir / PLAYBACK_ARTIFACT).as_posix()),
            "artifacts": updated["artifacts"] if updated else artifacts,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Create browser-compatible playback.mp4 for a finished analysis.",
    )
    parser.add_argument("job_id", help="Job UUID")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild playback.mp4 even if a valid file already exists",
    )
    args = parser.parse_args(argv)

    try:
        result = package_existing_job(args.job_id, force=args.force)
    except PackagingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"{result['status']}: {result['job_id']} -> {result['playback']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
