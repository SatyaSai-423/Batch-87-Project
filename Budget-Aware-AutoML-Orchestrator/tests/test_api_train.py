"""Tests for the dataset training API route."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import backend.api.routes.train as train_route
from backend.api.main import app


client = TestClient(app)


@pytest.fixture(autouse=True)
def _use_isolated_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    database_path = (tmp_path / "training.db").as_posix()
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{database_path}")
    for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE", "MYSQL_PASSWORD", "MYSQL_PORT"):
        monkeypatch.delenv(name, raising=False)


CLASSIFICATION_RESULT = {
    "best_model_name": "mock_classifier",
    "score": 0.95,
    "validation_score": 0.93,
    "validation_metric": "accuracy",
    "test_score": 0.95,
    "test_metric": "accuracy",
    "metric_used": "accuracy",
    "task_type": "classification",
    "requested_task_type": "auto",
    "resolved_task_type": "classification",
    "final_model_name": "mock_classifier",
    "final_model_family": "random_forest",
    "final_model_source": "flaml",
    "flaml_selection_score": 0.93,
    "time_budget": 10,
    "training_compute_time": 8.0,
    "final_training_reserve_seconds": 1.0,
    "final_training_time": 0.5,
    "budget_status": "within_budget",
    "budget_exceeded": False,
    "carbon": {
        "run_level": {
            "carbon_gco2e": None,
            "carbon_status": "unavailable",
        }
    },
    "training_time": 0.01,
    "search_time": 0.005,
    "cpu_usage": 12.0,
    "ram_usage": 34.0,
    "optuna_enabled": True,
    "optuna_status": "insufficient_budget",
    "optuna_model_family": "lightgbm",
    "optuna_model_name": "lgbm",
    "optuna_best_score": None,
    "optuna_best_params": {},
    "optuna_n_trials": 0,
    "optuna_completed_trials": 0,
    "optuna_pruned_trials": 0,
    "optuna_failed_trials": 0,
    "optuna_time": 0.0,
    "optuna_best_trial": None,
    "optuna_trials": [],
}
REGRESSION_RESULT = {
    **CLASSIFICATION_RESULT,
    "best_model_name": "mock_regressor",
    "score": 0.88,
    "validation_score": 0.82,
    "validation_metric": "r2",
    "test_score": 0.88,
    "test_metric": "r2",
    "metric_used": "r2",
    "task_type": "regression",
    "resolved_task_type": "regression",
}


class _FakeTrainer:
    """Small trainer replacement that avoids invoking FLAML."""

    result = CLASSIFICATION_RESULT

    def __init__(
        self,
        data,
        target_column,
        dataset_name,
        time_budget,
        dataset_source=None,
        task_type="auto",
        deadline=None,
        operation_started_at=None,
        algorithm_mode="proposed",
    ):
        self.data = data
        self.target_column = target_column
        self.dataset_name = dataset_name
        self.time_budget = time_budget
        self.dataset_source = dataset_source
        self.requested_task_type = task_type
        self.deadline = deadline
        self.operation_started_at = operation_started_at
        self.algorithm_mode = algorithm_mode
        type(self).algorithm_mode = algorithm_mode
        type(self).requested_task_type = task_type
        type(self).deadline = deadline
        type(self).operation_started_at = operation_started_at

    def run(self):
        return self.result


def _write_processed_file(directory: Path, filename: str = "processed_data.csv") -> None:
    (directory / filename).write_text("feature,target\n1,0\n2,1\n", encoding="utf-8")


def test_train_classification_request_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A classification training request returns the mocked result."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    monkeypatch.setattr(train_route, "AutoMLTrainer", _FakeTrainer)
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target", "time_budget": 1},
    )

    assert response.status_code == 200
    assert response.json()["task_type"] == "classification"
    assert response.json()["best_model_name"] == "mock_classifier"
    assert response.json()["optuna_status"] == "insufficient_budget"
    assert response.json()["score"] == CLASSIFICATION_RESULT["score"]
    assert response.json()["comparison"]["summary"]["validation_score"] == 0.93
    assert response.json()["comparison"]["summary"]["test_score"] == 0.95
    assert response.json()["comparison"]["summary"]["metric_name"] == "accuracy"
    assert response.json()["comparison"]["candidates"][0]["source"] == "flaml"
    assert response.json()["comparison"]["candidates"][0]["validation_score"] == 0.93
    assert response.json()["api_elapsed_time"] >= 0
    assert response.json()["training_compute_time"] == 8.0
    assert response.json()["training_time"] == response.json()["training_compute_time"]
    assert response.json()["comparison"]["summary"]["training_time"] == 8.0
    assert response.json()["end_to_end_elapsed_time"] == response.json()["api_elapsed_time"]
    assert _FakeTrainer.deadline - _FakeTrainer.operation_started_at == pytest.approx(1)
    assert _FakeTrainer.algorithm_mode == "proposed"


def test_train_budget_limited_result_is_not_reported_as_server_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BudgetLimitedTrainer(_FakeTrainer):
        def run(self):
            raise train_route.BudgetLimitedTrainingError(
                "selected_candidate_refit_budget_insufficient"
            )

    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    monkeypatch.setattr(train_route, "AutoMLTrainer", BudgetLimitedTrainer)
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target", "time_budget": 1},
    )

    assert response.status_code == 409
    assert response.headers["x-training-outcome"] == "budget_limited"
    assert response.json()["detail"] == (
        "Training incomplete: budget_limited "
        "(selected_candidate_refit_budget_insufficient)."
    )


def test_train_regression_request_succeeds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A regression training request returns the mocked regression result."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    monkeypatch.setattr(train_route, "AutoMLTrainer", _FakeTrainer)
    monkeypatch.setattr(_FakeTrainer, "result", REGRESSION_RESULT)
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target", "time_budget": 1},
    )

    assert response.status_code == 200
    assert response.json()["task_type"] == "regression"
    assert response.json()["metric_used"] == "r2"
    assert response.json()["resolved_task_type"] == "regression"
    assert response.json()["comparison"]["summary"]["metric_name"] == "r2"
    assert response.json()["comparison"]["summary"]["test_score"] == 0.88


def test_train_explicit_task_type_is_forwarded_to_trainer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    monkeypatch.setattr(train_route, "AutoMLTrainer", _FakeTrainer)
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={
            "filename": "processed_data.csv",
            "target_column": "target",
            "task_type": "regression",
        },
    )

    assert response.status_code == 200
    assert _FakeTrainer.requested_task_type == "regression"


def test_train_invalid_task_type_is_rejected_by_request_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={
            "filename": "processed_data.csv",
            "target_column": "target",
            "task_type": "clustering",
        },
    )

    assert response.status_code == 422


def test_train_invalid_processed_filename_returns_404(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing processed dataset returns not found."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/train",
        json={"filename": "missing.csv", "target_column": "target"},
    )

    assert response.status_code == 404


def test_train_invalid_time_budget_returns_validation_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-integer time budget is rejected by request validation."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target", "time_budget": "fast"},
    )

    assert response.status_code == 422


def test_train_missing_target_column_returns_validation_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The request schema requires a target column."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    _write_processed_file(tmp_path)

    response = client.post("/train", json={"filename": "processed_data.csv"})

    assert response.status_code == 422


def test_train_response_contains_required_metrics(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Training responses expose all key model and resource fields."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    monkeypatch.setattr(train_route, "AutoMLTrainer", _FakeTrainer)
    monkeypatch.setattr(_FakeTrainer, "result", CLASSIFICATION_RESULT)
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target"},
    )

    assert response.status_code == 200
    assert set(CLASSIFICATION_RESULT).issubset(response.json())
    assert response.json()["carbon"] == CLASSIFICATION_RESULT["carbon"]
    assert response.json()["comparison"]["resources"]["carbon_status"] == "unavailable"
    assert response.json()["api_elapsed_time"] >= 0


def test_train_response_normalizes_non_finite_values_for_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    monkeypatch.setattr(train_route, "AutoMLTrainer", _FakeTrainer)
    monkeypatch.setattr(
        _FakeTrainer,
        "result",
        {**CLASSIFICATION_RESULT, "score": float("nan"), "test_score": float("inf")},
    )
    _write_processed_file(tmp_path)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target"},
    )

    assert response.status_code == 200
    assert response.json()["score"] is None
    assert response.json()["test_score"] is None
    assert response.json()["comparison"]["summary"]["test_score"] is None


def test_train_requires_database_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Training fails clearly before running AutoML when history storage is unavailable."""
    monkeypatch.setattr(train_route, "UPLOADS_DIRECTORY", tmp_path)
    _write_processed_file(tmp_path)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE"):
        monkeypatch.delenv(name, raising=False)

    response = client.post(
        "/train",
        json={"filename": "processed_data.csv", "target_column": "target"},
    )

    assert response.status_code == 503
    assert "Configure DATABASE_URL" in response.json()["detail"]
