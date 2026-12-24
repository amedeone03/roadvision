"""Authentication, CSRF, rate-limit, and quota checks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import settings
from backend.auth import AuthConfigurationError, hash_password, validate_auth_configuration
from backend.db import connect, init_db, insert_job
from backend.main import app
from backend.uploads import STORED_FILENAME
from tests.auth_helpers import csrf_headers, login_client
from tests.conftest import TEST_ADMIN_PASSWORD, TEST_ADMIN_USERNAME


client = TestClient(app)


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
    monkeypatch.setattr(settings, "MAX_UPLOAD_BYTES", 100 * 1024 * 1024)
    monkeypatch.setattr(settings, "UPLOAD_CHUNK_SIZE", 1024)
    with connect() as connection:
        init_db(connection)
    return {
        "upload_root": upload_root,
        "api_data": api_data,
        "job_output": job_output,
    }


def _write_synthetic_mp4(path: Path, frames: int = 3) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        5.0,
        (64, 48),
    )
    assert writer.isOpened()
    for index in range(frames):
        writer.write(np.full((48, 64, 3), index * 40, dtype=np.uint8))
    writer.release()
    return path


def test_health_remains_public():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_docs_disabled_by_default():
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404


def test_protected_endpoints_require_auth(api_env, tmp_path):
    assert client.post("/api/videos").status_code in {401, 403, 422}
    assert client.post("/api/jobs", json={"video_id": "11111111-1111-1111-1111-111111111111"}).status_code in {
        401,
        403,
    }
    job_id = "22222222-2222-2222-2222-222222222222"
    assert client.get(f"/api/jobs/{job_id}").status_code == 401
    assert client.get(f"/api/jobs/{job_id}/summary").status_code == 401
    assert client.get(f"/api/jobs/{job_id}/artifacts/annotated.mp4").status_code == 401


def test_login_success_and_session(api_env):
    body = login_client(client)
    assert body["authenticated"] is True
    assert body["username"] == TEST_ADMIN_USERNAME
    session = client.get("/api/auth/session")
    assert session.status_code == 200
    assert session.json()["authenticated"] is True


def test_login_failure_is_generic(api_env):
    headers = csrf_headers(client)
    bad_user = client.post(
        "/api/auth/login",
        json={"username": "nope", "password": TEST_ADMIN_PASSWORD},
        headers=headers,
    )
    headers = csrf_headers(client)
    bad_pass = client.post(
        "/api/auth/login",
        json={"username": TEST_ADMIN_USERNAME, "password": "wrong"},
        headers=headers,
    )
    assert bad_user.status_code == 401
    assert bad_pass.status_code == 401
    assert bad_user.json()["detail"] == bad_pass.json()["detail"] == "invalid credentials"


def test_logout_invalidates_session(api_env, tmp_path):
    login_client(client)
    headers = csrf_headers(client)
    assert client.post("/api/auth/logout", headers=headers).status_code == 200
    assert client.get("/api/jobs/22222222-2222-2222-2222-222222222222").status_code == 401


def test_csrf_required_for_login(api_env):
    response = client.post(
        "/api/auth/login",
        json={"username": TEST_ADMIN_USERNAME, "password": TEST_ADMIN_PASSWORD},
        headers={"Origin": "http://testserver"},
    )
    assert response.status_code == 403


def test_csrf_rejects_untrusted_origin(api_env):
    token = client.get("/api/auth/csrf").json()["csrf_token"]
    response = client.post(
        "/api/auth/login",
        json={"username": TEST_ADMIN_USERNAME, "password": TEST_ADMIN_PASSWORD},
        headers={"X-CSRF-Token": token, "Origin": "https://evil.example"},
    )
    assert response.status_code == 403


def test_upload_and_job_without_auth_rejected(api_env, tmp_path):
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    with source.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("clip.mp4", handle, "video/mp4")},
            headers={"Origin": "http://testserver"},
        )
    assert response.status_code in {401, 403}


def test_authenticated_upload_and_range(api_env, tmp_path):
    login_client(client)
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        upload = client.post(
            "/api/videos",
            files={"file": ("clip.mp4", handle, "video/mp4")},
            headers=headers,
        )
    assert upload.status_code == 201
    video_id = upload.json()["video_id"]
    headers = csrf_headers(client)
    created = client.post("/api/jobs", json={"video_id": video_id}, headers=headers)
    assert created.status_code == 202
    job_id = created.json()["job_id"]

    # Mark completed with a playback file for range auth check.
    playback = api_env["job_output"] / job_id / "playback.mp4"
    playback.parent.mkdir(parents=True, exist_ok=True)
    playback.write_bytes(b"0123456789abcdef" * 64)
    for name in ("annotated.mp4", "observations.csv", "events.csv", "metadata.json"):
        (api_env["job_output"] / job_id / name).write_text("x", encoding="utf-8")
    with connect() as connection:
        connection.execute(
            "UPDATE jobs SET status='completed', artifacts=? WHERE job_id=?",
            (
                '["annotated.mp4","observations.csv","events.csv","metadata.json","playback.mp4"]',
                job_id,
            ),
        )
        connection.commit()

    ranged = client.get(
        f"/api/jobs/{job_id}/artifacts/playback.mp4",
        headers={"Range": "bytes=0-15"},
    )
    assert ranged.status_code == 206
    assert ranged.headers["content-type"].startswith("video/mp4")
    assert ranged.content == b"0123456789abcdef"


def test_path_traversal_still_blocked(api_env, tmp_path):
    login_client(client)
    response = client.get("/api/jobs/22222222-2222-2222-2222-222222222222/artifacts/../settings.py")
    assert response.status_code in {400, 404}


def test_login_rate_limit(api_env, monkeypatch):
    monkeypatch.setattr(settings, "LOGIN_RATE_LIMIT_ATTEMPTS", 3)
    monkeypatch.setattr(settings, "LOGIN_RATE_LIMIT_WINDOW_SECONDS", 900)
    for _ in range(3):
        headers = csrf_headers(client)
        response = client.post(
            "/api/auth/login",
            json={"username": TEST_ADMIN_USERNAME, "password": "wrong"},
            headers=headers,
        )
        assert response.status_code == 401
    headers = csrf_headers(client)
    limited = client.post(
        "/api/auth/login",
        json={"username": TEST_ADMIN_USERNAME, "password": "wrong"},
        headers=headers,
    )
    assert limited.status_code == 429


def test_active_job_limit(api_env, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_ACTIVE_JOBS", 1)
    login_client(client)
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        video_id = client.post(
            "/api/videos",
            files={"file": ("clip.mp4", handle, "video/mp4")},
            headers=headers,
        ).json()["video_id"]
    headers = csrf_headers(client)
    first = client.post("/api/jobs", json={"video_id": video_id}, headers=headers)
    assert first.status_code == 202
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        video_id2 = client.post(
            "/api/videos",
            files={"file": ("clip.mp4", handle, "video/mp4")},
            headers=headers,
        ).json()["video_id"]
    headers = csrf_headers(client)
    second = client.post("/api/jobs", json={"video_id": video_id2}, headers=headers)
    assert second.status_code == 503


def test_storage_quota_enforced(api_env, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_STORAGE_BYTES", 64)
    login_client(client)
    source = _write_synthetic_mp4(tmp_path / "clip.mp4")
    assert source.stat().st_size > 64
    headers = csrf_headers(client)
    with source.open("rb") as handle:
        response = client.post(
            "/api/videos",
            files={"file": ("clip.mp4", handle, "video/mp4")},
            headers=headers,
        )
    assert response.status_code == 507
    assert list(api_env["upload_root"].iterdir()) == []


def test_secure_cookie_flag(monkeypatch):
    # TestClient over HTTP drops Secure cookies; assert header construction directly.
    from fastapi import Response

    from backend.auth import set_session_cookie
    from backend.csrf import set_csrf_cookie

    monkeypatch.setattr(settings, "SECURE_COOKIES", True)
    response = Response()
    set_session_cookie(response, "session-id-for-test")
    set_csrf_cookie(response, "csrf-token-for-test")
    values = []
    if hasattr(response.headers, "getlist"):
        values = response.headers.getlist("set-cookie")
    else:
        values = [response.headers.get("set-cookie", "")]
    joined = "\n".join(values).lower()
    assert "secure" in joined
    assert "httponly" in joined
    assert "samesite=lax" in joined


def test_local_http_cookies_omit_secure(api_env, monkeypatch):
    monkeypatch.setattr(settings, "SECURE_COOKIES", False)
    headers = csrf_headers(client)
    response = client.post(
        "/api/auth/login",
        json={"username": TEST_ADMIN_USERNAME, "password": TEST_ADMIN_PASSWORD},
        headers=headers,
    )
    assert response.status_code == 200
    if hasattr(response.headers, "getlist"):
        values = response.headers.getlist("set-cookie")
    else:
        values = [response.headers.get("set-cookie", "")]
    set_cookie = "\n".join(values).lower()
    assert "httponly" in set_cookie
    assert "secure" not in set_cookie


def test_missing_auth_configuration_fails_closed(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_USERNAME", "")
    monkeypatch.setattr(settings, "ADMIN_PASSWORD_HASH", "")
    monkeypatch.setattr(settings, "SESSION_SECRET", "")
    with pytest.raises(AuthConfigurationError):
        validate_auth_configuration()


def test_hash_password_helper_roundtrip():
    hashed = hash_password("another-secret")
    assert hashed.startswith("$argon2")


def test_second_tab_does_not_break_the_first(api_env):
    first_tab = login_client(client)["csrf_token"]
    second_tab = client.get("/api/auth/session").json()["csrf_token"]
    assert second_tab == first_tab
    assert client.get("/api/auth/csrf").json()["csrf_token"] == first_tab

    headers = {"X-CSRF-Token": first_tab, "Origin": "http://testserver"}
    created = client.post("/api/jobs", json={"video_id": "not-a-uuid"}, headers=headers)
    assert created.status_code == 400  # past the CSRF check
    assert client.post("/api/auth/logout", headers=headers).status_code == 200
    assert client.get("/api/auth/session").json()["authenticated"] is False


def test_csrf_token_belongs_to_one_session(api_env):
    with TestClient(app) as other:
        other_token = login_client(other)["csrf_token"]
    own_token = login_client(client)["csrf_token"]
    assert own_token != other_token

    anonymous = TestClient(app).get("/api/auth/csrf").json()["csrf_token"]
    for token in (other_token, anonymous, "é"):
        response = client.post(
            "/api/auth/logout",
            headers={"X-CSRF-Token": token.encode("utf-8"), "Origin": "http://testserver"},
        )
        assert response.status_code == 403
    assert client.get("/api/auth/session").json()["authenticated"] is True


@pytest.mark.parametrize("username", ["amédée", "管理者", "admin\u200b"])
def test_non_ascii_username_is_a_counted_failed_login(api_env, monkeypatch, username):
    monkeypatch.setattr(settings, "LOGIN_RATE_LIMIT_ATTEMPTS", 1)
    with TestClient(app) as fresh:
        body = {"username": username, "password": TEST_ADMIN_PASSWORD}
        first = fresh.post("/api/auth/login", json=body, headers=csrf_headers(fresh))
        second = fresh.post("/api/auth/login", json=body, headers=csrf_headers(fresh))
    assert first.status_code == 401
    assert first.json()["detail"] == "invalid credentials"
    assert second.status_code == 429


def test_non_ascii_admin_username_can_sign_in(api_env, monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_USERNAME", "amédée")
    with TestClient(app) as fresh:
        assert login_client(fresh, username="amédée")["username"] == "amédée"


def test_lone_surrogates_in_login_do_not_cause_a_server_error(api_env):
    with TestClient(app, raise_server_exceptions=False) as fresh:
        headers = {**csrf_headers(fresh), "Content-Type": "application/json"}
        for body in (
            b'{"username": "\\ud800", "password": "x"}',
            b'{"username": "admin", "password": "\\ud800"}',
        ):
            assert fresh.post("/api/auth/login", content=body, headers=headers).status_code < 500


def _host_status(raw_setting: str, host: str) -> int:
    from fastapi import FastAPI
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    probe = FastAPI()
    probe.add_middleware(
        TrustedHostMiddleware, allowed_hosts=list(settings.parse_trusted_hosts(raw_setting))
    )
    probe.get("/health")(lambda: {"status": "ok"})
    return TestClient(probe).get("/health", headers={"Host": host}).status_code


def test_trusted_hosts_accept_ports_and_keep_the_health_check_working():
    assert settings.parse_trusted_hosts("") == ()
    assert settings.parse_trusted_hosts(" , ") == ()

    for raw in ("roadvision.example.com", "roadvision.example.com:8080"):
        assert _host_status(raw, "roadvision.example.com") == 200
        assert _host_status(raw, "roadvision.example.com:8080") == 200
        assert _host_status(raw, "127.0.0.1:8000") == 200  # container health check
        assert _host_status(raw, "evil.example") == 400


@pytest.mark.parametrize("template", [".env.example", ".env.azure.example"])
def test_trusted_host_templates_work_as_written(template):
    text = (Path(__file__).resolve().parents[1] / template).read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if "ROADVISION_TRUSTED_HOSTS=" in line]
    assert len(lines) == 1
    value = lines[0].split("=", 1)[1]
    assert ":" not in value
    assert _host_status(value, f"{value}:443") == 200
