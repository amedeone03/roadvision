#!/bin/sh
set -eu

mkdir -p /data/uploads /data/api /data/jobs
chown -R appuser:appuser /data

echo "roadvision-api: starting uvicorn on 0.0.0.0:8000"
exec runuser -u appuser -- uvicorn backend.main:app --host 0.0.0.0 --port 8000
