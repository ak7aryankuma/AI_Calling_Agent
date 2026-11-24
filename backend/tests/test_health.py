"""
Phase 1 health-check tests.

Runs entirely in-process — no PostgreSQL, Docker, or internet connection required.
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_check_status_200():
    """GET /health must return HTTP 200."""
    response = client.get("/health")
    assert response.status_code == 200


def test_health_check_body():
    """GET /health must return the expected JSON shape."""
    response = client.get("/health")
    body = response.json()
    assert body["status"] == "ok"
    assert "app" in body
    assert "version" in body
    assert "environment" in body


def test_health_check_app_name():
    """The app name in the response must match the configured value."""
    response = client.get("/health")
    body = response.json()
    assert body["app"] == "EstateVoice AI"


def test_root_endpoint():
    """GET / must return HTTP 200 and a welcome message."""
    response = client.get("/")
    assert response.status_code == 200
    assert "EstateVoice AI" in response.json()["message"]
