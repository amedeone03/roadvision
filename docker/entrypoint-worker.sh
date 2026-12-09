#!/bin/sh
set -eu

mkdir -p /data/uploads /data/api /data/jobs /models
chown -R appuser:appuser /data /models

if [ ! -f /models/yolo11n.pt ]; then
  echo "roadvision-worker: downloading yolo11n.pt into persistent /models volume"
  runuser -u appuser -- python -c "from ultralytics import YOLO; YOLO('/models/yolo11n.pt')"
fi

# RoadVision resolves detector.model_path relative to the process cwd (/app).
ln -sfn /models/yolo11n.pt /app/yolo11n.pt
chown -h appuser:appuser /app/yolo11n.pt 2>/dev/null || true

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "error: ffmpeg/ffprobe are required in the worker image" >&2
  exit 1
fi

echo "roadvision-worker: starting (device=${ROADVISION_WORKER_DEVICE:-cpu})"
exec runuser -u appuser -- python -m backend.worker
