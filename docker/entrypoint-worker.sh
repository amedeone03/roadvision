#!/bin/sh
set -eu

mkdir -p /data/uploads /data/api /data/jobs /models

# The published model files. Loading a .pt file can run code, so check it before use.
# backend/settings.py maps the same names to a model and an input size.
case "${ROADVISION_DETECTOR:-small-960}" in
  small-960)
    MODEL_FILE=yolo11s.pt
    MODEL_SHA256=85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5
    ;;
  nano-640)
    MODEL_FILE=yolo11n.pt
    MODEL_SHA256=0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1
    ;;
  *)
    echo "error: ROADVISION_DETECTOR must be small-960 or nano-640" >&2
    exit 1
    ;;
esac
MODEL=/models/$MODEL_FILE
MODEL_URL=https://github.com/ultralytics/assets/releases/download/v8.4.0/$MODEL_FILE

model_is_valid() {
  echo "$MODEL_SHA256  $1" | sha256sum -c --status -
}

if [ -f "$MODEL" ] && ! model_is_valid "$MODEL"; then
  echo "roadvision-worker: $MODEL has the wrong checksum; moving it to $MODEL.rejected" >&2
  mv -f "$MODEL" "$MODEL.rejected"
fi

if [ ! -f "$MODEL" ]; then
  echo "roadvision-worker: downloading $MODEL_FILE into persistent /models volume"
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
ln -sfn "$MODEL" "/app/$MODEL_FILE"
chown -h appuser:appuser "/app/$MODEL_FILE" 2>/dev/null || true

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "error: ffmpeg/ffprobe are required in the worker image" >&2
  exit 1
fi

echo "roadvision-worker: starting (device=${ROADVISION_WORKER_DEVICE:-cpu}, model=$MODEL_FILE)"
exec runuser -u appuser -- python -m backend.worker
