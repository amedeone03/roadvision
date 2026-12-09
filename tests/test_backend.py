"""FastAPI health checks. No video inference."""

from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unknown_endpoint_returns_404():
    response = client.get("/does-not-exist")
    assert response.status_code == 404
