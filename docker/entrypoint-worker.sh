#!/bin/sh
set -eu

mkdir -p /data/uploads /data/api /data/jobs /models

# The published yolo11n.pt. Loading a .pt file can run code, so check it before use.
MODEL=/models/yolo11n.pt
MODEL_URL=https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt
MODEL_SHA256=0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1

model_is_valid() {
  echo "$MODEL_SHA256  $1" | sha256sum -c --status -
}

if [ -f "$MODEL" ] && ! model_is_valid "$MODEL"; then
  echo "roadvision-worker: $MODEL has the wrong checksum; moving it to $MODEL.rejected" >&2
  mv -f "$MODEL" "$MODEL.rejected"
fi

if [ ! -f "$MODEL" ]; then
  echo "roadvision-worker: downloading yolo11n.pt into persistent /models volume"
  curl -fsSL --retry 5 --retry-all-errors -o "$MODEL.download" "$MODEL_URL"
  if ! model_is_valid "$MODEL.download"; then
    rm -f "$MODEL.download"
    echo "error: the downloaded model has the wrong checksum" >&2
    exit 1
  fi
  mv "$MODEL.download" "$MODEL"
fi

chown -R appuser:appuser /data /models

# RoadVision resolves detector.model_path relative to the process cwd (/app).
ln -sfn /models/yolo11n.pt /app/yolo11n.pt
chown -h appuser:appuser /app/yolo11n.pt 2>/dev/null || true

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "error: ffmpeg/ffprobe are required in the worker image" >&2
  exit 1
fi

echo "roadvision-worker: starting (device=${ROADVISION_WORKER_DEVICE:-cpu})"
exec runuser -u appuser -- python -m backend.worker
