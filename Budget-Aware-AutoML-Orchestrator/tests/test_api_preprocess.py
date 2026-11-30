"""Tests for the dataset preprocessing API route."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.api.routes.upload as upload_route
from backend.api.main import app


client = TestClient(app)


def _write_dataset(directory: Path, filename: str = "dataset.csv") -> Path:
    path = directory / filename
    path.write_text(
        "feature,category,target\n1,red,0\n2,blue,1\n2,blue,1\n",
        encoding="utf-8",
    )
    return path


def test_preprocess_stages_raw_dataset_and_returns_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The compatibility artifact remains raw until training creates its splits."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)
    _write_dataset(tmp_path)

    response = client.post(
        "/preprocess",
        json={"filename": "dataset.csv", "target_column": "target"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["processed_file"] == "processed_dataset.csv"
    assert payload["requested_task_type"] == "auto"
    assert payload["resolved_task_type"] == "classification"
    assert payload["original_rows"] == 3
    assert payload["final_rows"] == 3
    assert payload["removed_duplicates"] == 0
    assert payload["numeric_columns"] == ["feature"]
    assert payload["categorical_columns"] == ["category"]
    assert payload["preprocessing_fit_scope"] == "train_only"
    assert (tmp_path / "processed_dataset.csv").is_file()
    assert (tmp_path / "processed_dataset.csv").read_bytes() == (
        tmp_path / "dataset.csv"
    ).read_bytes()


def test_preprocess_missing_filename_returns_validation_error() -> None:
    """The request schema requires a filename."""
    response = client.post("/preprocess", json={"target_column": "target"})

    assert response.status_code == 422


def test_preprocess_missing_target_column_returns_validation_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request schema requires a target column."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)
    _write_dataset(tmp_path)

    response = client.post("/preprocess", json={"filename": "dataset.csv"})

    assert response.status_code == 422


def test_preprocess_missing_file_returns_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A dataset that was not uploaded returns not found."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/preprocess",
        json={"filename": "missing.csv", "target_column": "target"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Uploaded dataset not found"


def test_preprocess_invalid_target_returns_400(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An unknown target column is returned as a client error."""
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)
    _write_dataset(tmp_path)

    response = client.post(
        "/preprocess",
        json={"filename": "dataset.csv", "target_column": "missing"},
    )

    assert response.status_code == 400
    assert "Target column not found" in response.json()["detail"]


def test_preprocess_explicit_classification_overrides_auto_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)
    (tmp_path / "many_classes.csv").write_text(
        "feature,target\n" + "".join(f"{index},{index}\n" for index in range(30)),
        encoding="utf-8",
    )

    response = client.post(
        "/preprocess",
        json={
            "filename": "many_classes.csv",
            "target_column": "target",
            "task_type": "classification",
        },
    )

    assert response.status_code == 200
    assert response.json()["requested_task_type"] == "classification"
    assert response.json()["resolved_task_type"] == "classification"


def test_preprocess_rejects_explicit_regression_for_non_numeric_target(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(upload_route, "UPLOADS_DIRECTORY", tmp_path)
    (tmp_path / "labels.csv").write_text(
        "feature,target\n1,low\n2,high\n3,medium\n",
        encoding="utf-8",
    )

    response = client.post(
        "/preprocess",
        json={
            "filename": "labels.csv",
            "target_column": "target",
            "task_type": "regression",
        },
    )

    assert response.status_code == 400
    assert "numeric target" in response.json()["detail"]


