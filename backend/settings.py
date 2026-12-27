"""Local API settings. Tests may override these attributes."""

import os
import re
from pathlib import Path

# Uploaded videos are stored under <UPLOAD_ROOT>/<video_id>/video.mp4.
UPLOAD_ROOT = Path(os.environ.get("ROADVISION_UPLOAD_DIR", "data/uploads"))

# Reject any upload larger than this many bytes. Default: 100 MB.
MAX_UPLOAD_BYTES = int(os.environ.get("ROADVISION_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))

# Reject longer videos, so that one upload cannot hold the only worker until the
# job timeout. Default: 10 minutes. 0 disables the check.
MAX_VIDEO_SECONDS = float(os.environ.get("ROADVISION_MAX_VIDEO_SECONDS", "600"))

# Read the request body in chunks so large files are not held in memory.
UPLOAD_CHUNK_SIZE = 1024 * 1024

# SQLite job database and the single-worker lock file.
API_DATA_DIR = Path(os.environ.get("ROADVISION_API_DATA_DIR", "data/api"))
JOB_DB_PATH = API_DATA_DIR / "jobs.sqlite"
WORKER_LOCK_PATH = API_DATA_DIR / "worker.lock"

# Processing outputs are stored under <JOB_OUTPUT_ROOT>/<job_id>/.
JOB_OUTPUT_ROOT = Path(os.environ.get("ROADVISION_JOB_OUTPUT_DIR", "runs/jobs"))

# Worker loop and subprocess limits.
WORKER_POLL_SECONDS = float(os.environ.get("ROADVISION_WORKER_POLL_SECONDS", "2"))
WORKER_JOB_TIMEOUT_SECONDS = int(os.environ.get("ROADVISION_WORKER_JOB_TIMEOUT_SECONDS", "3600"))

# Optional CLI device override for the worker (cpu, mps, or cuda). Empty keeps RoadVision defaults.
WORKER_DEVICE = os.environ.get("ROADVISION_WORKER_DEVICE", "").strip()

# Model file and input size of each detector the worker can use. The container
# entrypoint downloads and checks the same files.
DETECTORS = {
    "small-960": ("yolo11s.pt", 960),
    "nano-640": ("yolo11n.pt", 640),
}
DETECTOR = os.environ.get("ROADVISION_DETECTOR", "").strip() or "small-960"
if DETECTOR not in DETECTORS:
    raise ValueError(f"ROADVISION_DETECTOR must be one of {', '.join(DETECTORS)}")

# Browser-compatible H.264 packaging (FFmpeg). Required before a new job is marked completed.
FFMPEG_BIN = os.environ.get("ROADVISION_FFMPEG_BIN", "ffmpeg")
FFPROBE_BIN = os.environ.get("ROADVISION_FFPROBE_BIN", "ffprobe")
PACKAGING_TIMEOUT_SECONDS = int(os.environ.get("ROADVISION_PACKAGING_TIMEOUT_SECONDS", "600"))

# Manual storage retention (days). Cleanup is dry-run by default; see backend.cleanup.
RETENTION_DAYS = int(os.environ.get("ROADVISION_RETENTION_DAYS", "14"))

# --- Single-admin authentication (fail closed when unset) ---
ADMIN_USERNAME = os.environ.get("ROADVISION_ADMIN_USERNAME", "").strip()
ADMIN_PASSWORD_HASH = os.environ.get("ROADVISION_ADMIN_PASSWORD_HASH", "").strip()
SESSION_SECRET = os.environ.get("ROADVISION_SESSION_SECRET", "").strip()
SESSION_TTL_SECONDS = int(os.environ.get("ROADVISION_SESSION_TTL_SECONDS", str(12 * 60 * 60)))
# Secure cookies for HTTPS. Keep false for local HTTP (Vite / localhost Docker).
SECURE_COOKIES = os.environ.get("ROADVISION_SECURE_COOKIES", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
SESSION_COOKIE_NAME = "roadvision_session"
CSRF_COOKIE_NAME = "roadvision_csrf"
CSRF_HEADER_NAME = "X-CSRF-Token"

# Comma-separated browser origins allowed for CSRF Origin/Referer checks.
_TRUSTED = os.environ.get(
    "ROADVISION_TRUSTED_ORIGINS",
    "http://127.0.0.1:5173,http://localhost:5173,http://127.0.0.1:8080,http://localhost:8080,http://127.0.0.1:18080,http://localhost:18080",
)
TRUSTED_ORIGINS = tuple(
    origin.strip().rstrip("/") for origin in _TRUSTED.split(",") if origin.strip()
)

# Optional Host header allow-list (comma-separated). Empty disables TrustedHostMiddleware.
# Ports are ignored, because the middleware compares hostnames only.
def parse_trusted_hosts(raw: str) -> tuple[str, ...]:
    hosts = [re.sub(r"(?<=[^:]):\d+$", "", item.strip()) for item in raw.split(",")]
    hosts = [host for host in hosts if host]
    if not hosts:
        return ()
    # The container health check and the SSH tunnel both use a loopback name.
    return tuple(dict.fromkeys([*hosts, "127.0.0.1", "localhost"]))


TRUSTED_HOSTS = parse_trusted_hosts(os.environ.get("ROADVISION_TRUSTED_HOSTS", ""))

# OpenAPI /docs and /redoc (disable for tighter production demos).
ENABLE_DOCS = os.environ.get("ROADVISION_ENABLE_DOCS", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

# Abuse / capacity controls.
LOGIN_RATE_LIMIT_ATTEMPTS = int(os.environ.get("ROADVISION_LOGIN_RATE_LIMIT_ATTEMPTS", "10"))
LOGIN_RATE_LIMIT_WINDOW_SECONDS = int(
    os.environ.get("ROADVISION_LOGIN_RATE_LIMIT_WINDOW_SECONDS", "900")
)
MAX_ACTIVE_JOBS = int(os.environ.get("ROADVISION_MAX_ACTIVE_JOBS", "2"))
# Total bytes across uploads + job outputs. Default 5 GiB.
MAX_STORAGE_BYTES = int(os.environ.get("ROADVISION_MAX_STORAGE_BYTES", str(5 * 1024 * 1024 * 1024)))
