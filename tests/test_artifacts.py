"""Artifact download and summary checks. No YOLO inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import settings
from backend.artifacts import summarize_metadata
from backend.db import (
    PLAYBACK_ARTIFACT,
    REQUIRED_ARTIFACTS,
    connect,
    init_db,
    insert_job,
    mark_completed,
)
from backend.main import app
from tests.auth_helpers import login_client


client = TestClient(app)


@pytest.fixture(autouse=True)
def _login(api_env):
    login_client(client)
    return None

COMPLETED_JOB = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
QUEUED_JOB = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
FIXTURE_METADATA = {
    "schema_version": 1,
    "configuration": {
        "detector": {
            "backend": "pytorch",
            "device": "mps",
            "model_path": "yolo11n.pt",
        },
        "video": {
            "input_path": "data/uploads/ignored/video.mp4",
            "output_dir": "runs/jobs/ignored",
        },
    },
    "counts": {
        "accepted_lane_frames": 12,
        "episodes": 2,
        "observations": 40,
    },
    "model": {
        "classes": [0, 2],
        "confidence": 0.25,
        "device": "mps",
        "path": "yolo11n.pt",
    },
    "timing": {
        "elapsed_seconds": 3.5,
        "frames_per_second": 10.0,
    },
    "video": {
        "container_frame_count": 30,
        "fps": 29.97,
        "frames_processed": 30,
        "height": 720,
        "path": "/secret/input.mp4",
        "width": 1280,
    },
}


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    upload_root = tmp_path / "uploads"
    api_data = tmp_path / "api"
    job_output = tmp_path / "jobs"
    upload_root.mkdir()
    api_data.mkdir()
    job_output.mkdir()

    monkeypatch.setattr(settings, "UPLOAD_ROOT", upload_root)
    monkeypatch.setattr(settings, "API_DATA_DIR", api_data)
    monkeypatch.setattr(settings, "JOB_DB_PATH", api_data / "jobs.sqlite")
    monkeypatch.setattr(settings, "WORKER_LOCK_PATH", api_data / "worker.lock")
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", job_output)

    with connect() as connection:
        init_db(connection)

    return {
        "job_output": job_output,
        "db_path": api_data / "jobs.sqlite",
    }


def _seed_completed_job(
    api_env,
    *,
    metadata: dict | None = FIXTURE_METADATA,
    with_playback: bool = True,
) -> Path:
    output_dir = api_env["job_output"] / COMPLETED_JOB
    output_dir.mkdir(parents=True)
    payload = {
        "annotated.mp4": b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 200,
        "observations.csv": "track_id,frame\n1,1\n",
        "events.csv": "track_id,start_frame,end_frame\n1,1,3\n",
        "metadata.json": json.dumps(metadata if metadata is not None else {}) + "\n",
    }
    if with_playback:
        payload[PLAYBACK_ARTIFACT] = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 200
    for name, content in payload.items():
        path = output_dir / name
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)

    artifacts = list(REQUIRED_ARTIFACTS)
    if with_playback:
        artifacts.append(PLAYBACK_ARTIFACT)
    with connect() as connection:
        insert_job(
            connection,
            job_id=COMPLETED_JOB,
            video_id="cccccccc-cccc-cccc-cccc-cccccccccccc",
            output_dir=str(output_dir.as_posix()),
        )
        mark_completed(connection, COMPLETED_JOB, artifacts=artifacts)
    return output_dir


def _seed_queued_job(api_env) -> None:
    with connect() as connection:
        insert_job(
            connection,
            job_id=QUEUED_JOB,
            video_id="dddddddd-dddd-dddd-dddd-dddddddddddd",
            output_dir=str((api_env["job_output"] / QUEUED_JOB).as_posix()),
        )


def test_artifact_retrieval_for_completed_job(api_env):
    output_dir = _seed_completed_job(api_env)
    response = client.get(f"/api/jobs/{COMPLETED_JOB}/artifacts/observations.csv")
    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert response.content == (output_dir / "observations.csv").read_bytes()
    assert "inline" in response.headers.get("content-disposition", "")


def test_download_header_and_media_types(api_env):
    _seed_completed_job(api_env)
    video = client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/annotated.mp4",
        params={"download": "true"},
    )
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")
    assert "attachment" in video.headers["content-disposition"]
    assert "annotated.mp4" in video.headers["content-disposition"]

    meta = client.get(f"/api/jobs/{COMPLETED_JOB}/artifacts/metadata.json")
    assert meta.status_code == 200
    assert "application/json" in meta.headers["content-type"]


def test_video_byte_range_seeking(api_env):
    output_dir = _seed_completed_job(api_env)
    full = (output_dir / PLAYBACK_ARTIFACT).read_bytes()

    ok = client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/{PLAYBACK_ARTIFACT}",
        headers={"Range": "bytes=0-9"},
    )
    assert ok.status_code == 206
    assert ok.headers["content-range"].startswith("bytes 0-9/")
    assert ok.content == full[:10]
    assert ok.headers.get("accept-ranges") == "bytes"
    assert ok.headers["content-type"].startswith("video/mp4")

    bad = client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/{PLAYBACK_ARTIFACT}",
        headers={"Range": "bytes=999999-1000000"},
    )
    assert bad.status_code in {416, 400}


def test_playback_artifact_is_served_for_completed_jobs(api_env):
    _seed_completed_job(api_env)
    response = client.get(f"/api/jobs/{COMPLETED_JOB}/artifacts/{PLAYBACK_ARTIFACT}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    status = client.get(f"/api/jobs/{COMPLETED_JOB}").json()
    assert status["playback_available"] is True
    summary = client.get(f"/api/jobs/{COMPLETED_JOB}/summary").json()
    assert summary["playback_available"] is True


def test_unknown_job_and_incomplete_job_are_rejected(api_env):
    _seed_queued_job(api_env)
    assert client.get(
        "/api/jobs/eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee/artifacts/annotated.mp4"
    ).status_code == 404
    assert client.get(
        f"/api/jobs/{QUEUED_JOB}/artifacts/annotated.mp4"
    ).status_code == 409
    assert client.get(
        f"/api/jobs/{QUEUED_JOB}/summary"
    ).status_code == 409


def test_unsupported_artifact_names_and_traversal(api_env):
    _seed_completed_job(api_env)
    assert client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/secret.txt"
    ).status_code == 400
    # Starlette normalizes ".." out of the route before our handler runs.
    assert client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/../settings.py"
    ).status_code in {400, 404}
    assert client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/%2e%2e/settings.py"
    ).status_code in {400, 404}


def test_missing_artifact_returns_404(api_env):
    output_dir = _seed_completed_job(api_env)
    (output_dir / "events.csv").unlink()
    assert client.get(
        f"/api/jobs/{COMPLETED_JOB}/artifacts/events.csv"
    ).status_code == 404


def test_summary_matches_representative_metadata(api_env):
    _seed_completed_job(api_env)
    response = client.get(f"/api/jobs/{COMPLETED_JOB}/summary")
    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == COMPLETED_JOB
    assert body["frames_processed"] == 30
    assert body["observation_count"] == 40
    assert body["episode_count"] == 2
    assert body["accepted_lane_frames"] == 12
    assert body["elapsed_seconds"] == 3.5
    assert body["processing_fps"] == 10.0
    assert body["video_width"] == 1280
    assert body["video_height"] == 720
    assert body["video_fps"] == 29.97
    assert body["model_name"] == "yolo11n.pt"
    assert body["device"] == "mps"
    assert body["backend"] == "pytorch"
    assert "/secret/" not in json.dumps(body)


def test_malformed_metadata_is_handled(api_env):
    output_dir = api_env["job_output"] / COMPLETED_JOB
    output_dir.mkdir(parents=True)
    for name in REQUIRED_ARTIFACTS:
        if name == "metadata.json":
            (output_dir / name).write_text("{not-json", encoding="utf-8")
        else:
            (output_dir / name).write_text("x", encoding="utf-8")
    with connect() as connection:
        insert_job(
            connection,
            job_id=COMPLETED_JOB,
            video_id="cccccccc-cccc-cccc-cccc-cccccccccccc",
            output_dir=str(output_dir.as_posix()),
        )
        mark_completed(connection, COMPLETED_JOB, artifacts=list(REQUIRED_ARTIFACTS))

    response = client.get(f"/api/jobs/{COMPLETED_JOB}/summary")
    assert response.status_code == 422
    assert "metadata" in response.json()["detail"].lower()


def test_summarize_metadata_ignores_absolute_paths():
    summary = summarize_metadata(FIXTURE_METADATA)
    assert summary["model_name"] == "yolo11n.pt"
    assert "path" not in summary
    assert all("/secret/" not in str(value) for value in summary.values())


EVENTS_HEADER = (
    "track_id,start_frame,end_frame,confirmation_frame,duration_frames,"
    "duration_s,positive_frames,interruption_frames,min_tau_proxy_s\n"
)


def _seed_events(api_env, events: str, observations: str = "") -> Path:
    metadata = json.loads(json.dumps(FIXTURE_METADATA))
    metadata["video"].update(fps=10.0, frames_processed=300)
    output_dir = _seed_completed_job(api_env, metadata=metadata)
    (output_dir / "events.csv").write_text(events, encoding="utf-8")
    (output_dir / "observations.csv").write_text(
        "frame,track_id,class_name\n" + observations, encoding="utf-8"
    )
    return output_dir


def test_events_have_video_times_and_the_usual_vehicle_type(api_env):
    _seed_events(
        api_env,
        EVENTS_HEADER + "7,101,103,103,3,0.3,3,0,1.5\n2,1,3,3,3,0.3,3,0,2.5\n",
        # Track 7 is briefly read as a car, but is mostly a truck.
        "1,2,car\n101,7,car\n102,7,car\n103,7,truck\n104,7,truck\n105,7,truck\n",
    )
    response = client.get(f"/api/jobs/{COMPLETED_JOB}/events")
    assert response.status_code == 200
    body = response.json()
    assert body["video_duration_seconds"] == 30.0
    assert body["events"] == [
        {
            "track_id": 2,
            "vehicle_type": "car",
            "start_frame": 1,
            "end_frame": 3,
            "start_seconds": 0.0,
            "end_seconds": 0.3,
        },
        {
            "track_id": 7,
            "vehicle_type": "truck",
            "start_frame": 101,
            "end_frame": 103,
            "start_seconds": 10.0,
            "end_seconds": 10.3,
        },
    ]
    # The time-based proxy must not reach the interface.
    assert "tau" not in response.text


def test_events_can_be_empty_or_lack_a_vehicle_type(api_env):
    output_dir = _seed_events(api_env, EVENTS_HEADER)
    url = f"/api/jobs/{COMPLETED_JOB}/events"
    assert client.get(url).json()["events"] == []

    (output_dir / "events.csv").write_text(EVENTS_HEADER + "2,1,3,3,3,0.3,3,0,\n")
    assert client.get(url).json()["events"][0]["vehicle_type"] is None
    (output_dir / "observations.csv").unlink()
    assert client.get(url).json()["events"][0]["vehicle_type"] is None


def test_events_reject_bad_files_and_unfinished_jobs(api_env):
    output_dir = _seed_events(api_env, EVENTS_HEADER + "2,one,3,3,3,0.3,3,0,\n")
    _seed_queued_job(api_env)
    url = f"/api/jobs/{COMPLETED_JOB}/events"
    assert client.get(url).status_code == 422
    (output_dir / "metadata.json").write_text('{"video": {"fps": 0}}')
    assert client.get(url).status_code == 422
    assert client.get(f"/api/jobs/{QUEUED_JOB}/events").status_code == 409


def test_events_require_sign_in(api_env):
    _seed_events(api_env, EVENTS_HEADER)
    assert TestClient(app).get(f"/api/jobs/{COMPLETED_JOB}/events").status_code == 401
