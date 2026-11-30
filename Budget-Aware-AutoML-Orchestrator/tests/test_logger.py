"""Tests for experiment result logging."""

from pathlib import Path

import pandas as pd

from automl.logger import ExperimentLogger


REQUIRED_COLUMNS = [
    "experiment_id",
    "timestamp",
    "dataset_name",
    "target_column",
    "task_type",
    "requested_task_type",
    "resolved_task_type",
    "dataset_hash",
    "best_model_name",
    "flaml_selected_model_family",
    "final_model_family",
    "final_model_source",
    "score",
    "validation_score",
    "final_refit_validation_score",
    "pareto_selected_validation_score",
    "validation_metric",
    "test_score",
    "test_metric",
    "search_time",
    "training_time",
    "training_compute_time",
    "final_training_time",
    "end_to_end_elapsed_time",
    "final_training_reserve_seconds",
    "budget_status",
    "budget_exceeded",
    "final_selection_method",
    "selected_trial",
    "selected_fidelity",
    "energy_wh",
    "energy_unit",
    "energy_status",
    "energy_source",
    "energy_scope",
    "energy_method",
    "carbon_gco2e",
    "carbon_unit",
    "carbon_status",
    "carbon_intensity_value",
    "carbon_intensity_unit",
    "carbon_intensity_gco2e_per_kwh",
    "carbon_intensity_source",
    "carbon_intensity_region",
    "carbon_calculation_method",
    "carbon_underlying_energy_status",
    "carbon_underlying_energy_source",
    "carbon_unavailable_reason",
    "cpu_usage",
    "ram_usage",
    "train_samples",
    "validation_samples",
    "test_samples",
    "random_seed",
    "time_budget",
    "metric_used",
]


def _experiment_result(score: float = 0.95) -> dict:
    return {
        "task_type": "classification",
        "best_model_name": "test_model",
        "flaml_selected_model_family": "random_forest",
        "final_model_family": "lightgbm",
        "score": score,
        "search_time": 1.00,      # ← Add this
        "training_time": 1.25,
        "cpu_usage": 20.0,
        "ram_usage": 50.0,
        "train_samples": 120,
        "validation_samples": 15,
        "test_samples": 15,
        "metric_used": "accuracy",
    }


def test_experiment_log_is_created_if_missing(tmp_path: Path) -> None:
    """Logging creates the CSV when it does not already exist."""
    log_path = tmp_path / "experiment_log.csv"

    ExperimentLogger(log_path).log_experiment("iris", "target", _experiment_result())

    assert log_path.is_file()


def test_new_experiment_row_is_appended(tmp_path: Path) -> None:
    """Logging preserves existing rows and appends a new row."""
    log_path = tmp_path / "experiment_log.csv"
    logger = ExperimentLogger(log_path)

    logger.log_experiment("iris", "target", _experiment_result(score=0.80))
    logger.log_experiment("iris", "target", _experiment_result(score=0.95))
    logged = pd.read_csv(log_path)

    assert len(logged) == 2
    assert logged["score"].tolist() == [0.80, 0.95]
    assert logged["experiment_id"].tolist() == ["EXP-0001", "EXP-0002"]


def test_all_required_columns_exist(tmp_path: Path) -> None:
    """The experiment log contains every required column."""
    log_path = tmp_path / "experiment_log.csv"

    ExperimentLogger(log_path).log_experiment("iris", "target", _experiment_result())
    logged = pd.read_csv(log_path)

    assert list(logged.columns) == REQUIRED_COLUMNS
    assert logged.loc[0, "flaml_selected_model_family"] == "random_forest"
    assert logged.loc[0, "final_model_family"] == "lightgbm"


def test_timestamp_is_written(tmp_path: Path) -> None:
    """Each logged experiment has a valid timestamp."""
    log_path = tmp_path / "experiment_log.csv"

    ExperimentLogger(log_path).log_experiment("iris", "target", _experiment_result())
    timestamp = pd.read_csv(log_path).loc[0, "timestamp"]

    assert pd.notna(timestamp)
    assert pd.to_datetime(timestamp, utc=True) is not None


def test_timestamp_matches_iso8601_format(tmp_path: Path) -> None:
    """Logged timestamps include ISO-8601 formatting information."""
    log_path = tmp_path / "experiment_log.csv"

    ExperimentLogger(log_path).log_experiment("iris", "target", _experiment_result())
    timestamp = pd.read_csv(log_path).loc[0, "timestamp"]

    assert isinstance(timestamp, str)
    assert "T" in timestamp and ("+" in timestamp or "Z" in timestamp)


def test_regression_log_entry_uses_r2_metric(tmp_path: Path) -> None:
    """Regression runs record the correct metric metadata."""
    log_path = tmp_path / "experiment_log.csv"
    result = {**_experiment_result(score=0.82), "task_type": "regression", "metric_used": "r2"}

    ExperimentLogger(log_path).log_experiment("housing", "price", result)
    logged = pd.read_csv(log_path)

    assert logged.loc[0, "task_type"] == "regression"
    assert logged.loc[0, "metric_used"] == "r2"
    assert logged.loc[0, "requested_task_type"] == "regression"
    assert logged.loc[0, "resolved_task_type"] == "regression"


def test_log_preserves_requested_and_resolved_task_types(tmp_path: Path) -> None:
    result = {
        **_experiment_result(),
        "task_type": "classification",
        "requested_task_type": "classification",
        "resolved_task_type": "classification",
    }

    ExperimentLogger(tmp_path / "experiment_log.csv").log_experiment(
        "classes",
        "target",
        result,
    )
    logged = pd.read_csv(tmp_path / "experiment_log.csv")

    assert logged.loc[0, "task_type"] == "classification"
    assert logged.loc[0, "requested_task_type"] == "classification"
    assert logged.loc[0, "resolved_task_type"] == "classification"


def test_classification_log_entry_uses_accuracy_metric(tmp_path: Path) -> None:
    """Classification runs record the accuracy metric metadata."""
    log_path = tmp_path / "experiment_log.csv"
    result = {**_experiment_result(score=0.91), "task_type": "classification", "metric_used": "accuracy"}

    ExperimentLogger(log_path).log_experiment("iris", "target", result)
    logged = pd.read_csv(log_path)

    assert logged.loc[0, "task_type"] == "classification"
    assert logged.loc[0, "metric_used"] == "accuracy"


def test_log_preserves_result_metrics_budget_and_carbon_provenance(
    tmp_path: Path,
) -> None:
    result = {
        **_experiment_result(),
        "requested_task_type": "auto",
        "resolved_task_type": "classification",
        "validation_score": 0.9,
        "validation_metric": "accuracy",
        "test_score": 0.95,
        "test_metric": "accuracy",
        "training_compute_time": 2.0,
        "final_training_time": 0.5,
        "end_to_end_elapsed_time": 3.0,
        "final_training_reserve_seconds": 1.0,
        "budget_status": "within_budget",
        "budget_exceeded": False,
        "final_selection_method": "flaml",
        "resource_telemetry": {
            "energy_wh": None,
            "energy_status": "unavailable",
            "energy_source": "none",
        },
        "carbon": {
            "run_level": {
                "carbon_gco2e": None,
                "carbon_unit": "gCO2e",
                "carbon_status": "unavailable",
                "carbon_intensity_value": None,
                "carbon_intensity_unit": None,
                "carbon_intensity_source": None,
                "calculation_method": "energy_kWh * intensity",
            }
        },
    }

    ExperimentLogger(tmp_path / "experiment_log.csv").log_experiment(
        "iris",
        "target",
        result,
    )
    logged = pd.read_csv(tmp_path / "experiment_log.csv").iloc[0]

    assert logged["validation_score"] == 0.9
    assert logged["test_score"] == 0.95
    assert logged["final_training_time"] == 0.5
    assert logged["budget_status"] == "within_budget"
    assert logged["energy_status"] == "unavailable"
    assert logged["carbon_status"] == "unavailable"
    assert pd.isna(logged["carbon_gco2e"])
