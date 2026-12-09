"""Shared pytest fixtures. Auth env is configured before backend settings import."""

from __future__ import annotations

import os

# Must run before test modules import backend.settings / backend.main.
TEST_ADMIN_USERNAME = "admin"
TEST_ADMIN_PASSWORD = "test-password-ok"
TEST_ADMIN_PASSWORD_HASH = (
    "$argon2id$v=19$m=65536,t=3,p=4$opuuCllthBLCFR+x/Sva8w$"
    "K25OIsddNqhqAI0TompPMcy1W0qEbxpIjccEn9ipNCY"
)
TEST_SESSION_SECRET = "test-session-secret-at-least-32-chars"

os.environ["ROADVISION_ADMIN_USERNAME"] = TEST_ADMIN_USERNAME
os.environ["ROADVISION_ADMIN_PASSWORD_HASH"] = TEST_ADMIN_PASSWORD_HASH
os.environ["ROADVISION_SESSION_SECRET"] = TEST_SESSION_SECRET
os.environ["ROADVISION_SECURE_COOKIES"] = "false"
os.environ["ROADVISION_ENABLE_DOCS"] = "false"
os.environ["ROADVISION_TRUSTED_ORIGINS"] = (
    "http://testserver,http://localhost,http://127.0.0.1,"
    "http://localhost:5173,http://127.0.0.1:5173,"
    "http://localhost:8080,http://127.0.0.1:8080,"
    "http://localhost:18080,http://127.0.0.1:18080"
)

import pytest
from fastapi.testclient import TestClient

from backend import settings
from backend.main import app


@pytest.fixture(autouse=True)
def _auth_settings(monkeypatch):
    monkeypatch.setattr(settings, "ADMIN_USERNAME", TEST_ADMIN_USERNAME)
    monkeypatch.setattr(settings, "ADMIN_PASSWORD_HASH", TEST_ADMIN_PASSWORD_HASH)
    monkeypatch.setattr(settings, "SESSION_SECRET", TEST_SESSION_SECRET)
    monkeypatch.setattr(settings, "SECURE_COOKIES", False)
    monkeypatch.setattr(settings, "ENABLE_DOCS", False)
    monkeypatch.setattr(
        settings,
        "TRUSTED_ORIGINS",
        (
            "http://testserver",
            "http://localhost",
            "http://127.0.0.1",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://localhost:18080",
            "http://127.0.0.1:18080",
        ),
    )
    monkeypatch.setattr(settings, "LOGIN_RATE_LIMIT_ATTEMPTS", 10)
    monkeypatch.setattr(settings, "LOGIN_RATE_LIMIT_WINDOW_SECONDS", 900)
    monkeypatch.setattr(settings, "MAX_ACTIVE_JOBS", 2)
    monkeypatch.setattr(settings, "MAX_STORAGE_BYTES", 5 * 1024 * 1024 * 1024)
    monkeypatch.setattr(settings, "SESSION_TTL_SECONDS", 12 * 60 * 60)


@pytest.fixture
def api_client():
    with TestClient(app) as client:
        yield client


def csrf_headers(client: TestClient, *, origin: str = "http://testserver") -> dict[str, str]:
    response = client.get("/api/auth/csrf")
    assert response.status_code == 200
    token = response.json()["csrf_token"]
    return {
        "X-CSRF-Token": token,
        "Origin": origin,
    }


def login_client(
    client: TestClient,
    *,
    username: str = TEST_ADMIN_USERNAME,
    password: str = TEST_ADMIN_PASSWORD,
    origin: str = "http://testserver",
) -> dict:
    headers = csrf_headers(client, origin=origin)
    response = client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return response.json()
