"""Tests for the FastAPI application entry point."""

from fastapi.testclient import TestClient

from backend.api.main import app


client = TestClient(app)


def test_root_returns_200() -> None:
    """The API health endpoint is available."""
    response = client.get("/")

    assert response.status_code == 200


def test_root_contains_expected_api_message() -> None:
    """The health endpoint identifies the running API."""
    response = client.get("/")

    assert response.json() == {"message": "Budget-Aware AutoML API Running"}


def test_docs_endpoint_returns_200() -> None:
    """Interactive API documentation is enabled."""
    response = client.get("/docs")

    assert response.status_code == 200
    assert "swagger" in response.text.lower()


def test_openapi_endpoint_returns_valid_schema() -> None:
    """The OpenAPI endpoint returns a schema with the registered routes."""
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert schema["openapi"].startswith("3.")
    assert {"/", "/upload", "/preprocess", "/train", "/history"}.issubset(schema["paths"])


def test_localhost_and_loopback_frontend_origins_are_allowed() -> None:
    """Both local Vite hostnames can call the API."""
    for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
        response = client.get("/", headers={"Origin": origin})

        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
