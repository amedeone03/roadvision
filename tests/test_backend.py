"""FastAPI health and upload checks. No RoadVision inference."""

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import settings
from backend.main import app
from backend.uploads import STORED_FILENAME
from tests.auth_helpers import csrf_headers, login_client


client = TestClient(app)


@pytest.fixture
def upload_root(tmp_path, monkeypatch):
    root = tmp_path / "uploads"
    root.mkdir()
    monkeypatch.setattr(settings, "UPLOAD_ROOT", root)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
    monkeypatch.setattr(settings, "UPLOAD_CHUNK_SIZE", 1024)
    return root


def _write_synthetic_mp4(path: Path, frames: int = 5) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5.0,
        (64, 48),
    )
    assert writer.isOpened(), "OpenCV could not create a synthetic MP4 for tests"
    for index in range(frames):
        frame = np.full((48, 64, 3), index * 20, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_endpoint_returns_404():
    response = client.get("/does-not-exist")
    assert response.status_code == 404


def test_upload_mp4_stores_file_under_uuid(upload_root, tmp_path):
    login_client(client)
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("drive.mp4", handle, "video/mp4")},
            headers=headers,
        )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == "uploaded"
    assert body["filename"] == "drive.mp4"
    assert body["size_bytes"] == source.stat().st_size
    assert body["size_bytes"] > 0

    stored = upload_root / body["video_id"] / STORED_FILENAME
    assert stored.is_file()
    assert stored.stat().st_size == body["size_bytes"]
    # The client filename must never become a path component.
    assert not (upload_root / "drive.mp4").exists()
    assert list(upload_root.iterdir()) == [upload_root / body["video_id"]]


def test_upload_ids_are_unique(upload_root, tmp_path):
    login_client(client)
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    ids = set()
    for _ in range(2):
        headers = csrf_headers(client)
        with source.open("rb") as handle:
            response = client.post(
                "/api/videos",
                files={"file": ("clip.mp4", handle, "video/mp4")},
                headers=headers,
            )
        assert response.status_code == 201
        ids.add(response.json()["video_id"])
    assert len(ids) == 2


def test_invalid_extension_is_rejected(upload_root, tmp_path):
    login_client(client)
    source = tmp_path / "notes.txt"
    source.write_text("not a video", encoding="utf-8")
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("notes.txt", handle, "text/plain")},
            headers=headers,
        )
    assert response.status_code == 400
    assert "mp4" in response.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_disguised_mp4_is_rejected_and_cleaned_up(upload_root, tmp_path):
    login_client(client)
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"this is not an mp4 container")
    headers = csrf_headers(client)
    with fake.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("fake.mp4", handle, "video/mp4")},
            headers=headers,
        )
    assert response.status_code == 400
    assert "readable" in response.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_empty_upload_is_rejected_and_cleaned_up(upload_root, tmp_path):
    login_client(client)
    empty = tmp_path / "empty.mp4"
    empty.write_bytes(b"")
    headers = csrf_headers(client)
    with empty.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("empty.mp4", handle, "video/mp4")},
            headers=headers,
        )
    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_oversized_upload_is_rejected_and_cleaned_up(upload_root, tmp_path, monkeypatch):
    login_client(client)
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 64)
    monkeypatch.setattr(settings, "UPLOAD_CHUNK_SIZE", 16)
    source = _write_synthetic_mp4(tmp_path / "large.mp4")
    assert source.stat().st_size > 64

    headers = csrf_headers(client)
    with source.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("large.mp4", handle, "video/mp4")},
            headers=headers,
        )
    assert response.status_code == 413
    assert "maximum" in response.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_missing_file_field_returns_422(upload_root):
    login_client(client)
    headers = csrf_headers(client)
    response = client.post("/api/videos", headers=headers)
    assert response.status_code == 422
    assert list(upload_root.iterdir()) == []
