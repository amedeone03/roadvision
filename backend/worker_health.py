"""Container health check for the worker.

    python -m backend.worker_health

Fails when FFmpeg is missing, or when the worker loop has not updated its heartbeat
file recently. The loop updates it while idle and while a job runs, so a long job is
healthy. A stuck analysis is stopped by the job timeout instead.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

from backend import settings

HEARTBEAT_SECONDS = 5.0
STALLED_AFTER_SECONDS = 30.0


def heartbeat_path() -> Path:
    return settings.WORKER_LOCK_PATH.with_name("worker.heartbeat")


def find_problem() -> str | None:
    for binary in (settings.FFMPEG_BIN, settings.FFPROBE_BIN):
        if shutil.which(binary) is None:
            return f"{binary} is not installed"
    try:
        age = time.time() - heartbeat_path().stat().st_mtime
    except OSError:
        return "the worker is not running"
    if age > STALLED_AFTER_SECONDS:
        return f"the worker has not responded for {age:.0f} seconds"
    return None


def main() -> int:
    problem = find_problem()
    if problem:
        print(f"unhealthy: {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
