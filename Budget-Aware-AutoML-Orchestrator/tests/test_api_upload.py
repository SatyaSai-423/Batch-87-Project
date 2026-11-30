"""Tests for the dataset upload API route."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

import backend.api.routes.upload as upload_route
from backend.api.main import app


client = TestClient(app)


def test_upload_valid_csv_returns_preview_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A valid CSV is saved and summarized in the response."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/upload",
        files={"file": ("people.csv", b"name,age\nAda,36\nLinus,55\n", "text/csv")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["filename"] == "people.csv"
    assert payload["rows"] == 2
    assert payload["columns"] == ["name", "age"]
    assert payload["preview"] == [{"name": "Ada", "age": 36}, {"name": "Linus", "age": 55}]
    assert (tmp_path / "people.csv").is_file()


def test_upload_rejects_non_csv_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Files without a CSV extension are rejected."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/upload",
        files={"file": ("people.txt", b"name\nAda\n", "text/plain")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "Only .csv files are supported"


def test_upload_rejects_empty_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An empty CSV upload returns a client error and is removed."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/upload",
        files={"file": ("empty.csv", b"", "text/csv")},
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()
    assert not (tmp_path / "empty.csv").exists()


def test_upload_invalid_csv_returns_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A parser failure is translated into an API error."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)

    def raise_parser_error(_: object) -> pd.DataFrame:
        raise pd.errors.ParserError("malformed CSV")

    monkeypatch.setattr(upload_route.DataLoader, "load_data", raise_parser_error)
    response = client.post(
        "/upload",
        files={"file": ("broken.csv", b"not really csv", "text/csv")},
    )

    assert response.status_code == 400
    assert response.json()["detail"] == "malformed CSV"
    assert not (tmp_path / "broken.csv").exists()


def test_upload_uses_temporary_upload_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The route writes uploaded files to the patched directory."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/upload",
        files={"file": ("saved.csv", b"value\n1\n", "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["filename"] == "saved.csv"
    assert (tmp_path / "saved.csv").read_text(encoding="utf-8") == "value\n1\n"
