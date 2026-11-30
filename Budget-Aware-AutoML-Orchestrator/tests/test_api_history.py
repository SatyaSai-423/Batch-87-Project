"""Tests for the experiment history API route."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from automl.database import save_experiment
from automl.migrate_history import migrate_history
from backend.api.main import app


client = TestClient(app)


@pytest.fixture(autouse=True)
def _use_isolated_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = (tmp_path / "history.db").as_posix()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path}")
    for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE", "MYSQL_PASSWORD", "MYSQL_PORT"):
        monkeypatch.delenv(name, raising=False)


def _record(experiment_id: str, task_type: str, score: float) -> dict[str, object]:
    return {
        "experiment_id": experiment_id,
        "timestamp": "2026-09-19T12:00:00+05:30",
        "dataset_name": "housing" if task_type == "regression" else "iris",
        "target_column": "price" if task_type == "regression" else "target",
        "task_type": task_type,
        "best_model_name": "regressor" if task_type == "regression" else "classifier",
        "score": score,
        "search_time": 1.5,
        "training_time": 2.0,
        "cpu_usage": 20.0,
        "ram_usage": 40.0,
        "train_samples": 80,
        "validation_samples": 10,
        "test_samples": 10,
        "random_seed": 42,
        "time_budget": 30,
        "metric_used": "r2" if task_type == "regression" else "accuracy",
    }


def test_empty_history_returns_empty_list() -> None:
    """An initialized database with no experiment rows returns an empty response."""
    response = client.get("/history")

    assert response.status_code == 200
    assert response.json() == []


def test_one_experiment_appears_in_history() -> None:
    """The API returns canonical application-history fields."""
    save_experiment(_record("EXP-0001", "classification", 0.9))
    records = client.get("/history").json()

    assert len(records) == 1
    assert records[0]["experiment_id"] == "EXP-0001"
    assert records[0]["dataset_name"] == "iris"
    assert records[0]["best_model"] == "classifier"
    assert records[0]["cpu"] == 20.0
    assert records[0]["ram"] == 40.0
    assert records[0]["run_id"] == "EXP-0001"
    assert records[0]["requested_task_type"] is None
    assert records[0]["resolved_task_type"] == "classification"
    assert records[0]["validation_score"] is None
    assert records[0]["test_score"] == records[0]["score"]
    assert records[0]["metric_name"] == "accuracy"
    assert records[0]["carbon_gco2e"] is None
    assert records[0]["carbon_status"] == "unavailable"


def test_multiple_experiments_preserve_order() -> None:
    """History records retain their insertion order."""
    save_experiment(_record("EXP-0001", "classification", 0.8))
    save_experiment(_record("EXP-0002", "regression", 0.7))
    records = client.get("/history").json()

    assert [record["experiment_id"] for record in records] == ["EXP-0001", "EXP-0002"]


def test_regression_experiment_appears_correctly() -> None:
    """Regression history rows preserve task and metric details."""
    save_experiment(_record("EXP-0001", "regression", 0.75))

    record = client.get("/history").json()[0]

    assert record["task_type"] == "regression"
    assert record["metric_used"] == "r2"
    assert record["dataset_name"] == "housing"


def test_classification_experiment_appears_correctly() -> None:
    """Classification history rows preserve task and metric details."""
    save_experiment(_record("EXP-0001", "classification", 0.95))

    record = client.get("/history").json()[0]

    assert record["task_type"] == "classification"
    assert record["metric_used"] == "accuracy"
    assert record["best_model"] == "classifier"


def test_history_response_contains_only_the_application_history_contract() -> None:
    """The API does not expose optimizer-only fields or compatibility aliases."""
    save_experiment(
        {
            **_record("EXP-0001", "classification", 0.95),
            "optuna_status": "completed",
            "optuna_best_params": {"learning_rate": 0.03},
        }
    )

    record = client.get("/history").json()[0]

    assert set(record) == {
        "id",
        "experiment_id",
        "dataset_name",
        "task_type",
        "best_model",
        "score",
        "training_time",
        "cpu",
        "ram",
        "timestamp",
        "target_column",
        "metric_used",
        "time_budget",
        "train_samples",
        "validation_samples",
        "test_samples",
        "random_seed",
        "run_id",
        "requested_task_type",
        "resolved_task_type",
        "dataset_hash",
        "validation_score",
        "test_score",
        "metric_name",
        "energy_wh",
        "energy_unit",
        "energy_status",
        "energy_source",
        "carbon_gco2e",
        "carbon_unit",
        "carbon_status",
        "carbon_intensity_value",
        "carbon_intensity_unit",
        "carbon_intensity_source",
        "carbon_calculation_method",
        "carbon_underlying_energy_status",
        "carbon_underlying_energy_source",
        "carbon_unavailable_reason",
    }
    assert not any(key.startswith("optuna_") for key in record)
    assert not {
        "search_time",
        "flaml_selection_score",
        "final_training_time",
    }.intersection(record)


def test_history_returns_migrated_legacy_record_without_detailed_search_time(
    tmp_path: Path,
) -> None:
    """Migrated history preserves an unrecorded legacy duration as null."""
    record = _record("EXP-0042", "classification", 0.95)
    record["search_time"] = None
    csv_path = tmp_path / "legacy-history.csv"
    pd.DataFrame([record]).to_csv(csv_path, index=False)

    assert migrate_history(csv_path) == (1, 0)
    response = client.get("/history")

    assert response.status_code == 200
    history_record = response.json()[0]
    assert history_record["experiment_id"] == "EXP-0042"
    assert history_record["training_time"] == 2.0
    assert "search_time" not in history_record
    assert history_record["dataset_name"] == "iris"
    assert history_record["best_model"] == "classifier"


def test_unconfigured_database_returns_service_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing database configuration is reported rather than shown as empty history."""
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE"):
        monkeypatch.delenv(name, raising=False)

    response = client.get("/history")

    assert response.status_code == 503
    assert "Configure DATABASE_URL" in response.json()["detail"]
