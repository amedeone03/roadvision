"""Local API settings. Tests may override these attributes."""

import os
from pathlib import Path

# Uploaded videos are stored under <UPLOAD_ROOT>/<video_id>/video.mp4.
UPLOAD_ROOT = Path(os.environ.get("ROADVISION_UPLOAD_DIR", "data/uploads"))

# Reject any upload larger than this many bytes. Default: 100 MB.
MAX_UPLOAD_BYTES = int(os.environ.get("ROADVISION_MAX_UPLOAD_BYTES", str(100 * 1024 * 1024)))

# Read the request body in chunks so large files are not held in memory.
UPLOAD_CHUNK_SIZE = 1024 * 1024
