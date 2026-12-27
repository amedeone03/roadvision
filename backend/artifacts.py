"""Serve artifacts of finished analyses and build analysis summaries."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from backend.db import PLAYBACK_ARTIFACT, SERVED_ARTIFACTS
from backend.jobs import (
    fetch_job,
    is_uuid,
    job_output_dir,
    playback_available,
    results_available,
)

ARTIFACT_MEDIA_TYPES = {
    "annotated.mp4": "video/mp4",
    "playback.mp4": "video/mp4",
    "observations.csv": "text/csv; charset=utf-8",
    "events.csv": "text/csv; charset=utf-8",
    "metadata.json": "application/json",
}


def require_job_results(job_id: str) -> dict:
    job = fetch_job(job_id)
    if not results_available(job):
        raise HTTPException(status_code=409, detail="job is not completed")
    return job


def resolve_artifact_path(job: dict, artifact_name: str) -> Path:
    if artifact_name not in SERVED_ARTIFACTS:
        raise HTTPException(status_code=400, detail="unsupported artifact name")
    if "/" in artifact_name or "\\" in artifact_name or ".." in artifact_name:
        raise HTTPException(status_code=400, detail="unsupported artifact name")

    output_dir = job_output_dir(job["job_id"]).resolve()
    candidate = (output_dir / artifact_name).resolve()
    try:
        candidate.relative_to(output_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="unsupported artifact name") from exc

    if not candidate.is_file() or candidate.stat().st_size <= 0:
        raise HTTPException(status_code=404, detail="artifact file is missing")
    return candidate


def artifact_response(job_id: str, artifact_name: str, *, download: bool = False) -> FileResponse:
    job = require_job_results(job_id)
    if artifact_name == PLAYBACK_ARTIFACT and job["status"] != "completed":
        raise HTTPException(status_code=409, detail="job is not completed")
    path = resolve_artifact_path(job, artifact_name)
    media_type = ARTIFACT_MEDIA_TYPES[artifact_name]
    if download:
        return FileResponse(
            path,
            media_type=media_type,
            filename=artifact_name,
            content_disposition_type="attachment",
        )
    return FileResponse(
        path,
        media_type=media_type,
        filename=artifact_name,
        content_disposition_type="inline",
    )


def _as_int(value) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _as_float(value) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _basename(value) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    return Path(value).name


def summarize_metadata(document: dict) -> dict:
    """Extract only fields supported by RoadVision metadata.json."""

    video = document.get("video") if isinstance(document.get("video"), dict) else {}
    counts = document.get("counts") if isinstance(document.get("counts"), dict) else {}
    timing = document.get("timing") if isinstance(document.get("timing"), dict) else {}
    model = document.get("model") if isinstance(document.get("model"), dict) else {}
    configuration = (
        document.get("configuration")
        if isinstance(document.get("configuration"), dict)
        else {}
    )
    detector = (
        configuration.get("detector")
        if isinstance(configuration.get("detector"), dict)
        else {}
    )
    backend = document.get("backend") if isinstance(document.get("backend"), dict) else {}

    frames_processed = _as_int(video.get("frames_processed"))
    observation_count = _as_int(counts.get("observations"))
    episode_count = _as_int(counts.get("episodes"))
    accepted_lane_frames = _as_int(counts.get("accepted_lane_frames"))
    elapsed_seconds = _as_float(timing.get("elapsed_seconds"))
    processing_fps = _as_float(timing.get("frames_per_second"))
    video_width = _as_int(video.get("width"))
    video_height = _as_int(video.get("height"))
    video_fps = _as_float(video.get("fps"))
    model_name = _basename(model.get("path"))
    device = model.get("device") if isinstance(model.get("device"), str) else None
    backend_name = None
    if isinstance(backend.get("name"), str):
        backend_name = backend["name"]
    elif isinstance(detector.get("backend"), str):
        backend_name = detector["backend"]

    return {
        "frames_processed": frames_processed,
        "observation_count": observation_count,
        "episode_count": episode_count,
        "accepted_lane_frames": accepted_lane_frames,
        "elapsed_seconds": elapsed_seconds,
        "processing_fps": processing_fps,
        "video_width": video_width,
        "video_height": video_height,
        "video_fps": video_fps,
        "model_name": model_name,
        "device": device,
        "backend": backend_name,
    }


def load_metadata(job: dict) -> dict:
    metadata_path = resolve_artifact_path(job, "metadata.json")
    try:
        document = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=422,
            detail="metadata.json is missing or malformed",
        ) from exc
    if not isinstance(document, dict):
        raise HTTPException(status_code=422, detail="metadata.json is missing or malformed")
    return document


def build_job_summary(job_id: str) -> dict:
    job = require_job_results(job_id)
    summary = summarize_metadata(load_metadata(job))
    summary["job_id"] = job_id
    summary["playback_available"] = playback_available(job)
    return summary


def read_episodes(path: Path) -> list[dict]:
    """Read the frame range and track of each row in events.csv."""

    try:
        with path.open(newline="", encoding="utf-8") as handle:
            episodes = [
                {
                    "track_id": int(row["track_id"]),
                    "start_frame": int(row["start_frame"]),
                    "end_frame": int(row["end_frame"]),
                }
                for row in csv.DictReader(handle)
            ]
    except (OSError, UnicodeDecodeError, csv.Error, KeyError, TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="events.csv is malformed") from exc
    return sorted(episodes, key=lambda item: (item["start_frame"], item["track_id"]))


def vehicle_types(path: Path, track_ids: set[int]) -> dict[int, str]:
    """Return the class each track was most often given in the whole video.

    The detector can change its mind between frames. One type per track keeps the
    same vehicle from being listed as a car in one episode and a truck in another.
    """

    votes: dict[int, Counter] = {}
    try:
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                track_id, name = _as_int(row.get("track_id")), row.get("class_name")
                if track_id in track_ids and name:
                    votes.setdefault(track_id, Counter())[name] += 1
    except (OSError, UnicodeDecodeError, csv.Error):
        return {}
    return {track_id: counter.most_common(1)[0][0] for track_id, counter in votes.items()}


def build_job_events(job_id: str) -> dict:
    """List a job's approach-evidence episodes with their position in the video."""

    job = require_job_results(job_id)
    summary = summarize_metadata(load_metadata(job))
    events = resolve_artifact_path(job, "events.csv")
    return events_document(job_id, summary, events, events.with_name("observations.csv"))


def events_document(job_id: str, summary: dict, events: Path, observations: Path) -> dict:
    """Combine a summary with the episode and observation tables of the same run."""

    fps = summary["video_fps"]
    if fps is None or not math.isfinite(fps) or fps <= 0:
        raise HTTPException(status_code=422, detail="metadata.json has no valid frame rate")

    episodes = read_episodes(events)
    # Without a readable observations file the times are still useful, so
    # vehicle_types returns nothing instead of failing.
    types = (
        vehicle_types(observations, {episode["track_id"] for episode in episodes})
        if episodes
        else {}
    )

    frames = summary["frames_processed"]
    return {
        "job_id": job_id,
        "video_duration_seconds": None if frames is None else round(frames / fps, 3),
        "events": [
            {
                **episode,
                "vehicle_type": types.get(episode["track_id"]),
                # Frame 1 is shown at 0 s, and the last frame stays up for one frame.
                "start_seconds": round((episode["start_frame"] - 1) / fps, 3),
                "end_seconds": round(episode["end_frame"] / fps, 3),
            }
            for episode in episodes
        ],
    }


# Re-export for tests that construct paths without a live DB row.
def safe_job_id(job_id: str) -> str:
    if not is_uuid(job_id):
        raise HTTPException(status_code=400, detail="invalid job_id")
    return job_id
