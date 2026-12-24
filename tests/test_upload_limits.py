"""Uploads are refused before the body is read, and long videos are rejected."""

from __future__ import annotations

import asyncio

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import settings
from backend.main import app
from backend.uploads import (
    MULTIPART_OVERHEAD_BYTES,
    STORED_FILENAME,
    clean_original_name,
    read_original_name,
)
from tests.auth_helpers import csrf_headers, login_client

BOUNDARY = "roadvision-test"
PART_HEADER = (
    f'--{BOUNDARY}\r\nContent-Disposition: form-data; name="file"; '
    'filename="clip.mp4"\r\nContent-Type: video/mp4\r\n\r\n'
).encode()


@pytest.fixture
def upload_env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "UPLOAD_ROOT", tmp_path / "uploads")
    monkeypatch.setattr(settings, "JOB_OUTPUT_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(settings, "JOB_DB_PATH", tmp_path / "jobs.sqlite")
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 1024 * 1024)
    settings.UPLOAD_ROOT.mkdir()
    return settings.UPLOAD_ROOT


def _post_raw(headers: dict[str, str], chunks: list[bytes]) -> tuple[int, int]:
    """Send an upload straight to the app; return (status, body chunks it read)."""

    read = 0
    status = 0

    async def receive():
        nonlocal read
        if read >= len(chunks):
            return {"type": "http.disconnect"}
        read += 1
        return {"type": "http.request", "body": chunks[read - 1], "more_body": read < len(chunks)}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/videos",
        "raw_path": b"/api/videos",
        "query_string": b"",
        "client": ("127.0.0.1", 1),
        "server": ("testserver", 80),
        "headers": [
            (key.lower().encode(), value.encode())
            for key, value in {
                "Host": "testserver",
                "Content-Type": f"multipart/form-data; boundary={BOUNDARY}",
                **headers,
            }.items()
        ],
    }
    asyncio.run(app(scope, receive, send))
    return status, read


def _signed_in_headers() -> dict[str, str]:
    client = TestClient(app)
    login_client(client)
    cookies = "; ".join(f"{cookie.name}={cookie.value}" for cookie in client.cookies.jar)
    return {**csrf_headers(client), "Cookie": cookies}


BODY = [PART_HEADER] + [b"x" * 65536] * 40


def test_signed_out_upload_gets_401_without_reading_the_body(upload_env):
    assert _post_raw({"Origin": "http://testserver"}, BODY) == (401, 0)


def test_upload_without_csrf_gets_403_without_reading_the_body(upload_env):
    headers = _signed_in_headers()
    del headers["X-CSRF-Token"]
    assert _post_raw(headers, BODY) == (403, 0)


def test_declared_oversized_upload_gets_413_without_reading_the_body(upload_env):
    too_big = settings.MAX_UPLOAD_BYTES + MULTIPART_OVERHEAD_BYTES + 1
    assert _post_raw({**_signed_in_headers(), "Content-Length": str(too_big)}, BODY) == (413, 0)


def test_oversized_upload_without_a_declared_size_stops_at_the_limit(upload_env):
    status, read = _post_raw(_signed_in_headers(), BODY)
    assert status == 413
    # 1 MiB plus overhead is 17 chunks of 64 KiB; the other 23 are never read.
    assert read <= 19
    assert list(upload_env.iterdir()) == []


def _write_video(path, *, frames: int, fps: float):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    assert writer.isOpened()
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    return path


def _upload(path, filename="clip.mp4"):
    client = TestClient(app)
    login_client(client)
    with path.open("rb") as handle:
        return client.post(
            "/api/videos",
            files={"file": (filename, handle, "video/mp4")},
            headers=csrf_headers(client),
        )


def test_video_longer_than_the_limit_is_rejected(upload_env, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_VIDEO_SECONDS", 60)
    response = _upload(_write_video(tmp_path / "long.mp4", frames=61, fps=1))
    assert response.status_code == 400
    assert response.json()["detail"] == "video is longer than the 1-minute limit"
    assert list(upload_env.iterdir()) == []


@pytest.mark.parametrize(("limit", "frames"), [(60, 60), (0, 90)])
def test_video_within_the_limit_or_without_a_limit_is_accepted(
    upload_env, tmp_path, monkeypatch, limit, frames
):
    monkeypatch.setattr(settings, "MAX_VIDEO_SECONDS", limit)
    assert _upload(_write_video(tmp_path / "ok.mp4", frames=frames, fps=1)).status_code == 201


def test_original_name_is_saved_beside_the_video(upload_env, tmp_path):
    response = _upload(_write_video(tmp_path / "ok.mp4", frames=3, fps=5), "Törn left.mp4")
    video_id = response.json()["video_id"]
    assert (upload_env / video_id / STORED_FILENAME).is_file()
    assert read_original_name(video_id) == "Törn left.mp4"
    assert read_original_name("missing") is None


def test_original_name_keeps_only_a_printable_basename():
    assert clean_original_name("../../etc/a\x00b\n.mp4") == "ab.mp4"
    assert clean_original_name("C:\\videos\\clip.mp4") == "clip.mp4"
    assert len(clean_original_name("a" * 400 + ".mp4")) == 255
