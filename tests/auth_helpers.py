"""Shared authentication helpers for API tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.conftest import TEST_ADMIN_PASSWORD, TEST_ADMIN_USERNAME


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
