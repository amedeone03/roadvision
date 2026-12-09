"""Local API settings. Tests may override these attributes."""

import os
from pathlib import Path

# Uploaded videos are stored under <UPLOAD_ROOT>/<video_id>/video.mp4.
UPLOAD_ROOT = Path(os.environ.get("ROADVISION_UPLOAD_DIR", "data/uploads"))

# Reject any upload larger than this many bytes. Default: 100 MB.
MAX_UPLOAD_BYTES = int(os.environ.get("ROADVISION_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))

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

# Browser-compatible H.264 packaging (FFmpeg). Required before a new job is marked completed.
FFMPEG_BIN = os.environ.get("ROADVISION_FFMPEG_BIN", "ffmpeg")
FFPROBE_BIN = os.environ.get("ROADVISION_FFPROBE_BIN", "ffprobe")
PACKAGING_TIMEOUT_SECONDS = int(os.environ.get("ROADVISION_PACKAGING_TIMEOUT_SECONDS", "600"))

# Manual storage retention (days). Cleanup is dry-run by default; see backend.cleanup.
RETENTION_DAYS = int(os.environ.get("ROADVISION_RETENTION_DAYS", "14"))
