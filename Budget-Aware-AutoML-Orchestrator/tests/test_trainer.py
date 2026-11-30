"""Tests for AutoMLTrainer behavior."""

from pathlib import Path
from types import SimpleNamespace
import json
import time

import pandas as pd
import pytest
from flaml.automl.task.factory import task_factory
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier

from automl.database import DatabasePersistenceError, list_experiments, save_experiment
import automl.optimizer as optimizer_module
import automl.optimizer.core as optimizer_core
import automl.optimizer.fidelity as optimizer_fidelity
import automl.trainer as trainer_module
from automl.optimizer import OptunaConfig, tune_selected_model
from automl.preprocessor import DataPreprocessor
from automl.trainer import AutoMLTrainer


EXPECTED_RESULT_KEYS = {
    "dataset_name",
    "target_column",
    "task_type",
    "requested_task_type",
    "resolved_task_type",
    "experiment_id",
    "run_id",
    "dataset_hash",
    "best_model_name",
    "final_model_name",
    "flaml_selected_model_family",
    "final_model_family",
    "final_model_source",
    "final_model_params",
    "final_selection_method",
    "score",
    "test_score",
    "test_metric",
    "validation_score",
    "final_refit_validation_score",
    "validation_metric",
    "metric_used",
    "preprocessing_fit_scope",
    "random_seed",
    "flaml_selection_score",
    "search_time",
    "flaml_search_time",
    "flaml_energy",
    "flaml_time_budget",
    "flaml_trial_limit",
    "flaml_overrun_margin_seconds",
    "final_training_time",
    "held_out_evaluation_time",
    "total_elapsed_time",
    "training_budget_definition",
    "training_mode",
    "data_split_id",
    "final_training_reserve_seconds",
    "post_training_reserve_seconds",
    "final_refit_energy",
    "final_refit_carbon",
    "optuna_min_remaining_seconds",
    "optuna_minimum_candidate_reserve_seconds",
    "optuna_requested_trial_limit",
    "optuna_trial_limit",
    "optuna_stop_reason",
    "training_time",
    "training_compute_time",
    "end_to_end_elapsed_time",
    "budget_status",
    "budget_exceeded",
    "budget_exceeded_reason",
    "optuna_budget_status",
    "optuna_budget_exceeded",
    "optuna_budget_exceeded_reason",
    "cpu_usage",
    "ram_usage",
    "resource_telemetry",
    "carbon",
    "total_budget",
    "train_samples",
    "validation_samples",
    "test_samples",
    "optuna_enabled",
    "optuna_status",
    "optuna_model_family",
    "optuna_model_name",
    "optuna_best_score",
    "optuna_best_params",
    "optuna_n_trials",
    "optuna_completed_trials",
    "optuna_pruned_trials",
    "optuna_failed_trials",
    "optuna_time",
    "optuna_best_trial",
    "optuna_trials",
    "time_budget",
    "mlflow_tracking",
    "mlflow_run_id",
    "comparison",
}


@pytest.fixture(autouse=True)
def _isolate_mlflow_tracking(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
	monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "BudgetAwareAutoML trainer tests")
	monkeypatch.setenv("OPTUNA_ENABLED", "false")
	monkeypatch.setenv(
		"DATABASE_URL",
		f"sqlite:///{(tmp_path / 'experiments.db').as_posix()}",
	)
	for name in (
		"CARBON_INTENSITY_VALUE",
		"CARBON_INTENSITY_UNIT",
		"CARBON_INTENSITY_SOURCE",
		"CARBON_INTENSITY_REGION",
	):
		monkeypatch.delenv(name, raising=False)
	monkeypatch.setenv("CARBON_INTENSITY_VALUE", "400")
	monkeypatch.setenv("CARBON_INTENSITY_UNIT", "gCO2e/kWh")
	monkeypatch.setenv("CARBON_INTENSITY_SOURCE", "test-grid-factor")


def _classification_data() -> pd.DataFrame:
    """Create balanced binary classification data."""
    return pd.DataFrame(
        {
            "feature": list(range(20)),
            "target": [0, 1] * 10,
        }
    )


def _regression_data() -> pd.DataFrame:
    """Create continuous regression data."""
    return pd.DataFrame(
        {
            "feature": list(range(20)),
            "target": [value + 0.5 for value in range(20)],
        }
    )


def test_detects_classification_task() -> None:
    """Binary targets are detected as classification."""
    trainer = AutoMLTrainer(_classification_data(), target_column="target")

    assert trainer.task_type == "classification"


def test_detects_regression_task() -> None:
    """Continuous targets are detected as regression."""
    trainer = AutoMLTrainer(_regression_data(), target_column="target")

    assert trainer.task_type == "regression"


def test_algorithm_mode_defaults_to_proposed_despite_optuna_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    trainer = AutoMLTrainer(_classification_data(), target_column="target")
    config = trainer_module.OptunaConfig.from_environment(
        enabled=trainer.algorithm_mode == "proposed",
    )

    assert trainer.algorithm_mode == "proposed"
    assert config.enabled is True


def test_explicit_baseline_mode_disables_optuna_despite_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPTUNA_ENABLED", "true")

    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        algorithm_mode="baseline",
    )
    config = trainer_module.OptunaConfig.from_environment(
        enabled=trainer.algorithm_mode == "proposed",
    )

    assert trainer.algorithm_mode == "baseline"
    assert config.enabled is False


def test_invalid_algorithm_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="algorithm_mode"):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            algorithm_mode="flaml-only",
        )


def test_detects_high_cardinality_integer_target_as_regression() -> None:
    """Continuous integer-valued targets are not treated as classes."""
    data = pd.DataFrame({"feature": list(range(30)), "target": list(range(100, 130))})

    trainer = AutoMLTrainer(data, target_column="target")

    assert trainer.task_type == "regression"


def test_explicit_classification_overrides_high_cardinality_heuristic() -> None:
    data = pd.DataFrame({"feature": list(range(30)), "target": list(range(30))})

    trainer = AutoMLTrainer(
        data,
        target_column="target",
        task_type="classification",
    )

    assert trainer.requested_task_type == "classification"
    assert trainer.task_type == "classification"


def test_explicit_regression_accepts_binary_numeric_target() -> None:
    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        task_type="regression",
    )

    assert trainer.task_type == "regression"


def test_explicit_classification_rejects_continuous_target() -> None:
    with pytest.raises(ValueError, match="binary or multiclass"):
        AutoMLTrainer(
            _regression_data(),
            target_column="target",
            task_type="classification",
        )


def test_explicit_regression_rejects_non_numeric_target() -> None:
    data = pd.DataFrame({"feature": [0, 1, 2], "target": ["1", "2", "3"]})

    with pytest.raises(ValueError, match="numeric target"):
        AutoMLTrainer(data, target_column="target", task_type="regression")


def test_invalid_target_type_raises_value_error() -> None:
    """Unsupported target types are rejected."""
    data = pd.DataFrame({"feature": [1, 2], "target": [[1], [2]]})

    with pytest.raises(ValueError, match="Unsupported target type"):
        AutoMLTrainer(data, target_column="target")


def test_split_data_returns_correct_sample_counts() -> None:
    """The split helper returns 80/10/10 sample counts."""
    trainer = AutoMLTrainer(_classification_data(), target_column="target")

    x_train, x_validation, x_test, y_train, y_validation, y_test = trainer._split_data()

    assert [len(x_train), len(x_validation), len(x_test)] == [16, 2, 2]
    assert [len(y_train), len(y_validation), len(y_test)] == [16, 2, 2]


@pytest.mark.parametrize(
    ("time_budget", "expected_flaml_budget", "expected_search_deadline"),
    [
        (10, 7.0, 107.75),
        (30, 3.0, 121.75),
        (60, 36.0, 149.25),
        (90, 54.0, 179.25),
        (120, 72.0, 209.25),
    ],
)
def test_training_deadline_uses_configured_optuna_max_for_common_budgets(
    monkeypatch: pytest.MonkeyPatch,
    time_budget: int,
    expected_flaml_budget: float,
    expected_search_deadline: float,
) -> None:
    clock = SimpleNamespace(now=100.0)
    fit_arguments: list[dict[str, object]] = []
    optuna_arguments: list[dict[str, object]] = []

    class RecordingAutoML(_FakeAutoML):
        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            return super().fit(x_train, y_train, **kwargs)

    def fake_tune(**kwargs):
        optuna_arguments.append(kwargs)
        return {
            "optuna_status": "failed",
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

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "AutoML", RecordingAutoML)
    monkeypatch.setattr(trainer_module, "tune_selected_model", fake_tune)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    with pytest.raises(
        trainer_module.ParetoSelectionError,
        match="no_high_fidelity_candidate",
    ):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            time_budget=time_budget,
        ).train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(expected_flaml_budget)
    assert optuna_arguments[0]["deadline"] == pytest.approx(
        expected_search_deadline
    )
    assert optuna_arguments[0]["n_trials"] == 20
    assert "x_test" not in optuna_arguments[0]
    assert "y_test" not in optuna_arguments[0]


def test_telemetry_checkpoint_time_counts_toward_global_training_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=100.0)
    checkpoint_durations = iter([2.0, 3.0])
    fit_arguments: list[dict[str, object]] = []
    optuna_arguments: list[dict[str, object]] = []

    class TimedCollector:
        def start(self) -> None:
            self.started_at = clock.now

        def checkpoint(self) -> trainer_module.RunTelemetry:
            clock.now += next(checkpoint_durations)
            return _energy_result(0.0)

        def stop(self) -> trainer_module.RunTelemetry:
            return trainer_module.RunTelemetry(
                wall_time_seconds=clock.now - self.started_at,
                wall_time_status="measured",
            )

    class TimedAutoML(_FakeAutoML):
        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            super().fit(x_train, y_train, **kwargs)
            clock.now += 4.0
            return self

    def fake_tune(**kwargs):
        optuna_arguments.append(kwargs)
        return {
            "optuna_status": "failed",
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

    collector = TimedCollector()
    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", lambda: collector)
    monkeypatch.setattr(trainer_module, "AutoML", TimedAutoML)
    monkeypatch.setattr(trainer_module, "tune_selected_model", fake_tune)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    with pytest.raises(
        trainer_module.BudgetLimitedTrainingError,
        match="budget_constrained_model_refit_budget_insufficient",
    ):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            time_budget=10,
        ).train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(5.75)
    assert optuna_arguments == []


def test_synchronous_flaml_fit_overrun_is_reported_and_stops_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)

    class SlowAutoML(_FakeAutoML):
        def fit(self, x_train, y_train, **kwargs):
            super().fit(x_train, y_train, **kwargs)
            clock.now = 11.0
            return self

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "AutoML", SlowAutoML)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")
    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        lambda **kwargs: pytest.fail("Optuna must not start after the FLAML overrun"),
    )

    with pytest.raises(
        trainer_module.BudgetLimitedTrainingError,
        match="budget_constrained_model_refit_budget_insufficient",
    ):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            time_budget=10,
        ).train()

    assert clock.now == 11.0


def test_flaml_model_is_refit_when_search_uses_its_deadline_reserve_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)

    class TimedAutoML(_FakeAutoML):
        def fit(self, x_train, y_train, **kwargs):
            super().fit(x_train, y_train, **kwargs)
            return self

    def finish_past_optuna_deadline(**kwargs):
        clock.now = kwargs["deadline"] + 0.2
        return {
            "optuna_status": "completed",
            "optuna_best_score": 1.0,
            "optuna_best_params": {"n_estimators": 10},
            "optuna_n_trials": 1,
            "optuna_completed_trials": 1,
            "optuna_pruned_trials": 0,
            "optuna_failed_trials": 0,
            "optuna_time": 1.0,
            "optuna_best_trial": 0,
            "optuna_trials": [],
            "optuna_budget_status": "fit_completed_after_optuna_deadline",
            "optuna_budget_exceeded": True,
            "optuna_budget_exceeded_reason": (
                "An Optuna fidelity-stage operation crossed the Optuna deadline."
            ),
        }

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "AutoML", TimedAutoML)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        finish_past_optuna_deadline,
    )
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
        algorithm_mode="proposed",
    ).train()

    assert result["final_model_source"] == "flaml"
    assert result["final_selection_method"] == "flaml_budget_constrained"
    assert result["optuna_budget_status"] == "fit_completed_after_optuna_deadline"
    assert clock.now == pytest.approx(7.95)
    assert clock.now < 10


class _FakeAutoML:
    """Minimal estimator substitute for testing the trainer workflow."""

    best_estimator = "fake_model"
    best_config = {"n_estimators": 1}
    model = RandomForestClassifier(n_estimators=1)

    def fit(self, x_train, y_train, **kwargs):
        """Record the fit call without running model selection."""
        self.task = kwargs["task"]
        return self

    def predict(self, features):
        """Return valid predictions for the detected task."""
        if self.task == "classification":
            return [0] * len(features)
        return [0.0] * len(features)


class _ScriptedCheckpointEnergySource:
    def __init__(
        self,
        intervals: list[trainer_module.RunTelemetry],
        final_interval: trainer_module.RunTelemetry,
    ) -> None:
        self.intervals = iter(intervals)
        self.final_interval = final_interval
        self.start_count = 0
        self.checkpoint_count = 0
        self.stop_count = 0

    def start(self) -> None:
        self.start_count += 1

    def checkpoint(self) -> trainer_module.RunTelemetry:
        self.checkpoint_count += 1
        return next(self.intervals)

    def stop(self) -> None:
        self.stop_count += 1

    def result(self) -> trainer_module.RunTelemetry:
        return self.final_interval


def _energy_result(
    energy_wh: float | None,
    *,
    status: str = "measured",
    source: str = "test_emi",
) -> trainer_module.RunTelemetry:
    if status == "unavailable":
        return trainer_module.RunTelemetry.unavailable()
    return trainer_module.RunTelemetry(
        energy_wh=energy_wh,
        energy_status=status,
        energy_source=source,
        energy_scope="test package energy scope",
        energy_method="test sequential counter delta in Wh",
    )


@pytest.mark.parametrize(
    ("flaml_interval", "expected_energy", "expected_status"),
    [
        (_energy_result(2.5), 2.5, "measured"),
        (_energy_result(0.0), 0.0, "measured"),
        (_energy_result(None, status="unavailable"), None, "unavailable"),
    ],
)
def test_flaml_search_records_aggregate_energy_without_changing_workflow_energy(
    flaml_interval: trainer_module.RunTelemetry,
    expected_energy: float | None,
    expected_status: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _ScriptedCheckpointEnergySource(
        [
            _energy_result(3.0, source="preceding_work"),
            flaml_interval,
            _energy_result(0.5, source="before_final_refit"),
            _energy_result(0.75, source="final_refit"),
        ],
        _energy_result(4.0, source="following_work"),
    )
    collector = trainer_module.RunTelemetryCollector([source])
    monkeypatch.setattr(
        trainer_module,
        "RunTelemetryCollector",
        lambda: collector,
    )
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
        algorithm_mode="baseline",
    ).train()

    assert result["flaml_energy"] == {
        "energy_wh": expected_energy,
        "energy_status": expected_status,
        "energy_source": "none" if expected_energy is None else "test_emi",
        "energy_scope": (
            "unavailable" if expected_energy is None else "test package energy scope"
        ),
        "energy_method": (
            "unavailable"
            if expected_energy is None
            else "test sequential counter delta in Wh"
        ),
        "energy_unavailable_source": None,
        "energy_unavailable_reason": None,
        "energy_fallback_source": None,
        "measurement_level": "aggregate_search",
        "measurement_boundary": (
            "Complete FLAML AutoML.fit() search operation; excludes "
            "validation prediction/scoring, Optuna, and final refit."
        ),
        "candidate_energy_comparison_eligible": False,
    }
    assert result["resource_telemetry"].energy_wh == (
        None if expected_energy is None else 8.25 + expected_energy
    )
    assert result["final_refit_energy"]["energy_wh"] == 0.75
    assert source.start_count == 1
    assert source.checkpoint_count == 4
    assert source.stop_count == 1


def test_flaml_energy_is_separate_from_optuna_stage_and_workflow_energy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    intervals = [
        _energy_result(1.0, source="preceding_work"),
        _energy_result(1000.0, source="flaml_search"),
        _energy_result(7.0, source="between_phases"),
        _energy_result(0.1, source="test_emi"),
        _energy_result(7.0, source="between_stages"),
        _energy_result(0.2, source="test_emi"),
        _energy_result(7.0, source="between_stages"),
        _energy_result(0.3, source="test_emi"),
        _energy_result(0.0, source="before_final_refit"),
        _energy_result(0.0, source="final_refit"),
    ]
    source = _ScriptedCheckpointEnergySource(
        intervals,
        _energy_result(0.4, source="workflow_tail"),
    )
    collector = trainer_module.RunTelemetryCollector([source])
    monkeypatch.setattr(
        trainer_module,
        "RunTelemetryCollector",
        lambda: collector,
    )
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(
        trainer_module,
        "calculate_metric",
        lambda *args: 0.9,
    )
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    monkeypatch.setattr(
        optimizer_core,
        "RunTelemetryCollector",
        lambda: pytest.fail("Optuna must reuse the trainer telemetry collector."),
    )
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_N_TRIALS", "1")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
    ).train()

    stages = result["optuna_trials"][0]["stage_history"]
    assert result["flaml_energy"]["energy_wh"] == 1000.0
    assert result["flaml_energy"]["measurement_level"] == "aggregate_search"
    assert result["flaml_energy"]["candidate_energy_comparison_eligible"] is False
    assert [stage["energy_wh"] for stage in stages] == [0.1, 0.2, 0.3]
    assert all(stage["task_type"] == "classification" for stage in stages)
    assert all(stage["quality_metric"] == "accuracy" for stage in stages)
    assert all(stage["data_split_id"].startswith("sha256:") for stage in stages)
    assert all(stage["measurement_boundary"] for stage in stages)
    assert [stage["energy_measurement_type"] for stage in stages] == [
        "measured",
        "measured",
        "measured",
    ]
    assert stages[0]["promotion_decision"] == "promoted_to_medium"
    assert stages[1]["promotion_decision"] == "promoted_to_high"
    assert result["optuna_trials"][0]["trial_energy_wh"] == pytest.approx(0.6)
    assert result["flaml_selection_score"] == 0.9
    assert result["optuna_best_score"] == 0.8
    assert result["final_model_source"] == "optuna"
    assert result["resource_telemetry"].energy_wh == pytest.approx(1023.0)
    assert result["final_refit_energy"]["energy_wh"] == 0.0
    assert source.checkpoint_count == 10
    assert source.start_count == 1
    assert source.stop_count == 1


@pytest.mark.parametrize(
    ("task_type", "target_values", "expected_metric"),
    [
        ("classification", [0, 1] * 50, "accuracy"),
        ("regression", [value + 0.5 for value in range(100)], "r2"),
    ],
)
def test_training_fits_preprocessor_on_split_training_features_only(
    task_type: str,
    target_values: list[int] | list[float],
    expected_metric: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Classification and regression split before fitting features without targets."""
    data = pd.DataFrame(
        {
            "numeric": list(range(100)),
            "category": ["red", "blue", "green", "red"] * 25,
            "target": target_values,
        }
    )
    trainer = AutoMLTrainer(
        data,
        target_column="target",
        time_budget=10,
        algorithm_mode="baseline",
    )
    split = trainer._split_data()
    fitted_features: list[pd.DataFrame] = []
    automl_fit_calls: list[tuple[pd.DataFrame, pd.Series, dict[str, object]]] = []
    original_preprocessor = trainer_module.DataPreprocessor

    class RecordingPreprocessor(original_preprocessor):
        def fit(self, X, y=None):
            fitted_features.append(X.copy())
            return super().fit(X, y)

    class RecordingAutoML(_FakeAutoML):
        def fit(self, X, y, **kwargs):
            automl_fit_calls.append((X.copy(), y.copy(), kwargs.copy()))
            return super().fit(X, y, **kwargs)

    monkeypatch.setattr(trainer_module, "DataPreprocessor", RecordingPreprocessor)
    monkeypatch.setattr(trainer_module, "AutoML", RecordingAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    result = trainer.train()

    assert len(fitted_features) == 1
    pd.testing.assert_frame_equal(fitted_features[0], split[0])
    assert "target" not in fitted_features[0].columns
    pd.testing.assert_series_equal(automl_fit_calls[0][1], split[3])
    pd.testing.assert_series_equal(automl_fit_calls[0][2]["y_val"], split[4])
    assert not {"x_test", "y_test"}.intersection(automl_fit_calls[0][2])
    assert trainer._preprocessor is not None
    pd.testing.assert_frame_equal(
        automl_fit_calls[0][0],
        trainer._preprocessor.transform(split[0]),
    )
    pd.testing.assert_frame_equal(
        automl_fit_calls[0][2]["X_val"],
        trainer._preprocessor.transform(split[1]),
    )
    assert result["preprocessing_fit_scope"] == "train_only"
    assert result["metric_used"] == expected_metric
    assert len(trainer._trained_model.predict(data.drop(columns=["target"]))) == len(data)


def test_run_returns_all_expected_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A completed run returns the complete result schema."""
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 20.0)
    monkeypatch.setattr(
        trainer_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=50.0),
    )

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        dataset_name="classification_fixture",
        algorithm_mode="baseline",
    ).run()

    assert set(result) == EXPECTED_RESULT_KEYS
    assert result["experiment_id"].startswith("EXP-")
    history = list_experiments()
    history_record = next(
        row for row in history if row["dataset_name"] == "classification_fixture"
    )
    assert history_record["task_type"] == "classification"
    assert history_record["metric_used"] == "accuracy"
    assert not any(key.startswith("optuna_") for key in history_record)


def test_run_uses_mysql_history_for_next_experiment_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    log_path = tmp_path / "experiment_log.csv"
    log_path.write_text("experiment_id\nEXP-0060\n", encoding="utf-8")
    monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", log_path)
    save_experiment(
        {
            "experiment_id": "EXP-0068",
            "timestamp": "2026-09-19T12:00:00+05:30",
            "dataset_name": "existing",
            "task_type": "classification",
            "best_model_name": "existing_model",
            "score": 0.9,
            "training_time": 1.0,
        }
    )

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        algorithm_mode="baseline",
    ).run()

    assert result["experiment_id"] == "EXP-0069"
    history = list_experiments()
    assert len(history) == 2
    assert len({record["experiment_id"] for record in history}) == 2


def test_invalid_dataframe_raises_error() -> None:
    """Non-DataFrame input is rejected."""
    with pytest.raises(TypeError, match="data must be a pandas DataFrame"):
        AutoMLTrainer([1, 2, 3], target_column="target")


def test_missing_target_values_raise_error() -> None:
    """Missing target values are rejected before training."""
    data = pd.DataFrame({"feature": [1, 2], "target": [0, None]})

    with pytest.raises(ValueError, match="target column cannot contain missing values"):
        AutoMLTrainer(data, target_column="target")


def test_run_generates_report_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """A successful run creates both markdown reports."""
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 20.0)
    monkeypatch.setattr(
        trainer_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=50.0),
    )

    AutoMLTrainer(
        _classification_data(),
        target_column="target",
        dataset_name="test_data",
        algorithm_mode="baseline",
    ).run()

    baseline_report = tmp_path / "baseline_metrics.md"
    split_report = tmp_path / "dataset_split.md"
    assert baseline_report.is_file()
    assert split_report.is_file()
    assert "test_data" in baseline_report.read_text(encoding="utf-8")
    assert "Train samples" in split_report.read_text(encoding="utf-8")


def test_invalid_time_budget_raises_value_error() -> None:
    """A non-positive budget is rejected by the trainer."""
    with pytest.raises(ValueError, match="time_budget must be greater than zero"):
        AutoMLTrainer(_classification_data(), target_column="target", time_budget=0)


def test_run_response_contains_best_model_score_and_metric(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The completed run exposes the main model result fields."""
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 25.0)
    monkeypatch.setattr(
        trainer_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=60.0),
    )

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        algorithm_mode="baseline",
    ).run()

    assert result["best_model_name"] == "fake_model"
    assert "score" in result
    assert result["metric_used"] == "accuracy"


def test_run_response_tracks_cpu_and_ram_usage(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Resource usage is reported alongside the model score."""
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 35.0)
    monkeypatch.setattr(
        trainer_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=65.0),
    )

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        algorithm_mode="baseline",
    ).run()

    assert result["cpu_usage"] == 35.0
    assert result["ram_usage"] == 65.0


def test_run_handles_regression_task_with_mocked_flaml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Regression runs still return a valid model result payload."""
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", tmp_path / "experiment_log.csv")
    monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 15.0)
    monkeypatch.setattr(
        trainer_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=40.0),
    )

    result = AutoMLTrainer(
        _regression_data(),
        target_column="target",
        dataset_name="regression_fixture",
        algorithm_mode="baseline",
    ).run()

    assert result["task_type"] == "regression"
    assert result["metric_used"] == "r2"
    assert result["test_metric"] == "r2"
    assert result["test_score"] == result["score"]
    assert result["validation_metric"] == "r2"
    assert result["validation_score"] == result["final_refit_validation_score"]
    assert result["requested_task_type"] == "auto"
    assert result["resolved_task_type"] == "regression"
    assert result["best_model_name"] == "fake_model"
    comparison = result["comparison"]
    assert comparison["summary"]["metric_name"] == "r2"
    assert comparison["summary"]["validation_score"] == result["validation_score"]
    assert (
        comparison["summary"]["final_refit_validation_score"]
        == result["final_refit_validation_score"]
    )
    assert comparison["summary"]["test_score"] == result["test_score"]
    assert all(
        candidate["metric_name"] == "r2"
        for candidate in comparison["candidates"]
    )
    assert all("test_score" not in candidate for candidate in comparison["candidates"])
    history = list_experiments()
    assert history[0]["dataset_name"] == "regression_fixture"
    assert history[0]["task_type"] == "regression"
    assert history[0]["metric_used"] == "r2"
    assert history[0]["training_time"] == pytest.approx(result["training_compute_time"])
    assert result["training_time"] == result["training_compute_time"]
    assert "search_time" not in history[0]
    assert "flaml_selection_score" not in history[0]
    assert "final_training_time" not in history[0]


def test_optuna_tuned_model_is_refit_and_test_score_is_returned(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Optuna receives FLAML's selected family and its parameters train the final model."""
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        trainer_module.ExperimentLogger,
        "DEFAULT_LOG_PATH",
        tmp_path / "experiment_log.csv",
    )
    monkeypatch.setenv("OPTUNA_ENABLED", "false")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")
    tune_calls: list[dict[str, object]] = []
    final_fit_calls: list[dict[str, object]] = []
    events: list[str] = []

    def fake_tune(**kwargs):
        tune_calls.append(kwargs)
        return {
            "optuna_status": "completed",
            "optuna_best_score": 0.75,
            "optuna_best_params": {"max_depth": 7},
            "optuna_n_trials": 2,
            "optuna_completed_trials": 2,
            "optuna_pruned_trials": 0,
            "optuna_failed_trials": 0,
            "optuna_time": 0.1,
            "optuna_best_trial": 1,
            "optuna_trials": [
                {
                    "trial_number": 1,
                    "state": "COMPLETE",
                    "score": 0.75,
                    "duration": 0.05,
                    "params": {"max_depth": 4},
                    "status": "completed",
                    "stage_durations": {"high": 0.05},
                    "stage_history": [
                        {
                            "trial_number": 1,
                            "model_family": "lightgbm",
                            "task_type": "classification",
                            "fidelity": "high",
                            "resource": {
                                "parameter": "n_estimators",
                                "allocated": 100,
                                "maximum": 100,
                            },
                            "validation_score": 0.75,
                            "quality_metric": "accuracy",
                            "data_split_id": kwargs["data_split_id"],
                            "energy_wh": 0.2,
                            "energy_status": "calculated",
                            "energy_source": "windows_emi_v2",
                            "energy_scope": "Intel RAPL package domain",
                            "energy_method": "validated package counter delta converted to Wh",
                            "energy_measurement_type": "measured",
                            "measurement_boundary": (
                                "One reached fidelity stage including validation scoring."
                            ),
                            "promotion_decision": "completed_at_high",
                            "budget_status": "within_budget",
                            "deadline_crossed": False,
                        }
                    ],
                }
            ],
        }

    class FinalModel:
        def predict(self, features):
            return [0] * len(features)

    def fake_final_fit(**kwargs):
        events.append("refit")
        final_fit_calls.append(kwargs)
        return FinalModel()

    original_preprocessor = trainer_module.DataPreprocessor
    original_selector = trainer_module.select_pareto_candidate
    original_metric = trainer_module.calculate_metric
    test_indices: set[object] = set()
    validation_indices: set[object] = set()
    test_transform_preprocessors: list[object] = []
    final_validation_metric_actuals: list[object] = []

    class RecordingPreprocessor(original_preprocessor):
        def transform(self, features):
            if set(features.index) == test_indices:
                events.append("test_transform")
                test_transform_preprocessors.append(self)
            return super().transform(features)

    def recording_selector(analysis):
        assert not hasattr(analysis, "x_test")
        assert not hasattr(analysis, "y_test")
        events.append("selection")
        return original_selector(analysis)

    def recording_metric(actual, predicted, task):
        if events and events[-1] == "final_validation_predict":
            assert actual is split[4]
            assert actual is not split[5]
            final_validation_metric_actuals.append(actual)
            events.append("final_validation_metric")
        if actual is split[5]:
            events.append("test_metric")
        return original_metric(actual, predicted, task)

    class FinalModel:
        def predict(self, features):
            if set(features.index) == validation_indices:
                events.append("final_validation_predict")
            else:
                assert set(features.index) == test_indices
                assert events[-1] == "test_transform"
                events.append("test_predict")
            return [0] * len(features)

    monkeypatch.setattr(trainer_module, "tune_selected_model", fake_tune)
    monkeypatch.setattr(trainer_module, "fit_final_model", fake_final_fit)
    monkeypatch.setattr(trainer_module, "DataPreprocessor", RecordingPreprocessor)
    monkeypatch.setattr(
        trainer_module,
        "select_pareto_candidate",
        recording_selector,
    )
    monkeypatch.setattr(trainer_module, "calculate_metric", recording_metric)

    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        dataset_name="classification_fixture",
        time_budget=10,
    )
    split = trainer._split_data()
    validation_indices = set(split[1].index)
    test_indices = set(split[2].index)
    monkeypatch.setattr(trainer, "_split_data", lambda: split)
    result = trainer.run()
    _, _, x_test, _, y_validation, y_test = split

    assert len(tune_calls) == 1
    assert tune_calls[0]["best_estimator"] == "lgbm"
    assert len(tune_calls[0]["x_train"]) == len(split[0])
    assert "target" not in tune_calls[0]["x_train"].columns
    assert tune_calls[0]["y_train"] is split[3]
    assert len(tune_calls[0]["x_validation"]) == len(split[1])
    assert "target" not in tune_calls[0]["x_validation"].columns
    assert tune_calls[0]["y_validation"] is split[4]
    assert not {"x_test", "y_test"}.intersection(tune_calls[0])
    assert "features_preprocessed" not in tune_calls[0]
    assert trainer._preprocessor is not None
    pd.testing.assert_frame_equal(
        tune_calls[0]["x_train"],
        trainer._preprocessor.transform(split[0]),
    )
    pd.testing.assert_frame_equal(
        tune_calls[0]["x_validation"],
        trainer._preprocessor.transform(split[1]),
    )
    assert len(final_fit_calls) == 1
    assert events.index("selection") < events.index("refit")
    assert events.index("refit") < events.index("final_validation_predict")
    assert events.index("final_validation_predict") < events.index(
        "final_validation_metric"
    )
    assert events.index("final_validation_metric") < events.index("test_transform")
    assert events.index("test_transform") < events.index("test_predict")
    assert events.index("test_predict") < events.index("test_metric")
    assert trainer._preprocessor is not None
    assert test_transform_preprocessors == [trainer._preprocessor]
    assert result["pareto_analysis"]["production_model_selection_integration"] is True
    assert "x_test" not in final_fit_calls[0]
    assert "y_test" not in final_fit_calls[0]
    assert len(final_fit_calls[0]["x_train"]) == len(split[0])
    assert final_fit_calls[0]["y_train"] is split[3]
    assert final_fit_calls[0]["parameters"] == {"max_depth": 4}
    assert "features_preprocessed" not in final_fit_calls[0]
    pd.testing.assert_frame_equal(
        final_fit_calls[0]["x_train"],
        trainer._preprocessor.transform(split[0]),
    )
    assert result["flaml_selection_score"] == pytest.approx(
        trainer_module.calculate_metric(y_validation, [0] * len(y_validation), "classification")
    )
    final_refit_validation_score = original_metric(
        y_validation,
        [0] * len(y_validation),
        "classification",
    )
    assert final_validation_metric_actuals == [y_validation]
    assert result["final_refit_validation_score"] == pytest.approx(
        final_refit_validation_score
    )
    assert result["validation_score"] == pytest.approx(
        final_refit_validation_score
    )
    assert result["pareto_selected_validation_score"] == 0.75
    assert result["comparison"]["summary"]["final_refit_validation_score"] == (
        result["final_refit_validation_score"]
    )
    csv_record = pd.read_csv(tmp_path / "experiment_log.csv").iloc[-1]
    assert csv_record["final_refit_validation_score"] == pytest.approx(
        result["final_refit_validation_score"]
    )
    assert csv_record["pareto_selected_validation_score"] == pytest.approx(0.75)
    assert result["score"] == pytest.approx(
        trainer_module.calculate_metric(y_test, [0] * len(x_test), "classification")
    )
    assert result["optuna_best_score"] == 0.75
    assert result["optuna_best_trial"] == 1
    assert result["optuna_model_family"] == "lightgbm"
    assert result["optuna_model_name"] == "lgbm"
    assert result["experiment_id"] == "EXP-0001"
    history = list_experiments()[0]
    assert history["best_model"] == "lgbm"
    assert history["score"] == result["score"]
    assert history["training_time"] == pytest.approx(result["training_compute_time"])
    assert result["training_time"] == result["training_compute_time"]
    assert "search_time" not in history
    assert "flaml_selection_score" not in history
    assert "final_training_time" not in history
    assert not any(key.startswith("optuna_") for key in history)
    assert result["final_model_name"] == "lgbm"
    assert result["final_model_family"] == "lightgbm"
    assert result["final_model_source"] == "optuna"
    assert result["final_model_params"] == {"max_depth": 4}
    assert result["final_selection_method"] == "pareto"
    assert result["pareto_candidate_count"] == 1
    assert result["pareto_frontier_size"] == 1
    assert result["pareto_selected_trial"] == 1
    assert result["pareto_selected_validation_score"] == 0.75
    assert result["pareto_selected_energy_wh"] == 0.2
    assert result["pareto_selected_energy_source"] == "windows_emi_v2"
    assert result["pareto_selected_fidelity"] == "high"
    assert result["pareto_selected_resource"]["allocated"] == 100
    assert result["final_selection_objectives"] == [
        "validation_quality_max",
        "candidate_stage_carbon_gco2e_min",
    ]
    assert result["pareto_selection_objective"] == (
        "maximize_validation_quality_minimize_candidate_stage_carbon"
    )
    assert result["pareto_selected_carbon_gco2e"] == pytest.approx(0.08)
    assert result["pareto_selected_carbon_scope"] == "candidate_fidelity_stage"
    assert result["pareto_analysis"]["methodology"]["carbon_objective"] == (
        "minimize_candidate_stage_carbon_gco2e"
    )
    assert result["pareto_analysis"]["methodology"]["quality_tolerance"] == 0.0
    assert (
        result["pareto_analysis"]["methodology"]["selection_quality_tolerance"]
        == 0.02
    )
    assert result["comparison"]["summary"]["carbon_selection"]["intensity"] == {
        "gco2e_per_kwh": 400.0,
        "region": None,
        "source": "test-grid-factor",
        "unit": "gCO2e/kWh",
        "value": 400.0,
    }
    assert (
        result["comparison"]["carbon_accounting"]["final_refit"]["energy_wh"]
        == result["final_refit_energy"]["energy_wh"]
    )


def test_contribution_final_selection_ignores_flaml_validation_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
        algorithm_mode="proposed",
    )
    split = trainer._split_data()
    y_validation = split[4]
    monkeypatch.setattr(trainer, "_split_data", lambda: split)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(
        _FakeAutoML,
        "best_config",
        {"selected_by": "flaml"},
        raising=False,
    )
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")
    monkeypatch.setattr(
        trainer_module,
        "calculate_metric",
        lambda actual, predicted, task: 0.99 if actual is y_validation else 0.4,
    )
    selected_params = {"selected_by": "pareto"}
    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        lambda **kwargs: {
            "optuna_status": "completed",
            "optuna_best_score": 0.2,
            "optuna_best_params": {"selected_by": "study-best"},
            "optuna_n_trials": 1,
            "optuna_completed_trials": 1,
            "optuna_pruned_trials": 0,
            "optuna_failed_trials": 0,
            "optuna_time": 0.1,
            "optuna_best_trial": 0,
            "optuna_trials": [
                {
                    "trial_number": 4,
                    "state": "COMPLETE",
                    "status": "completed",
                    "params": selected_params,
                    "stage_durations": {"high": 0.05},
                    "stage_history": [
                        {
                            "trial_number": 4,
                            "model_family": "lightgbm",
                            "task_type": "classification",
                            "fidelity": "high",
                            "resource": {
                                "parameter": "n_estimators",
                                "allocated": 100,
                                "maximum": 100,
                            },
                            "validation_score": 0.75,
                            "quality_metric": "accuracy",
                            "data_split_id": kwargs["data_split_id"],
                            "energy_wh": 0.3,
                            "energy_status": "calculated",
                            "energy_source": "windows_emi_v2",
                            "energy_scope": "Intel RAPL package domain",
                            "energy_method": "validated package counter delta converted to Wh",
                            "energy_measurement_type": "measured",
                            "measurement_boundary": "one fidelity stage",
                            "promotion_decision": "completed_at_high",
                            "budget_status": "within_budget",
                            "deadline_crossed": False,
                        }
                    ],
                }
            ],
        },
    )
    final_fit_calls: list[dict[str, object]] = []

    class FinalModel:
        def predict(self, features):
            return [0] * len(features)

    def fake_final_fit(**kwargs):
        final_fit_calls.append(kwargs)
        return FinalModel()

    monkeypatch.setattr(trainer_module, "fit_final_model", fake_final_fit)

    result = trainer.train()

    assert result["flaml_selection_score"] == 0.99
    assert result["optuna_best_score"] == 0.2
    assert result["pareto_selected_validation_score"] == 0.75
    assert result["final_refit_validation_score"] == 0.99
    assert result["validation_score"] == result["final_refit_validation_score"]
    assert result["score"] == 0.4
    assert len(final_fit_calls) == 1
    assert final_fit_calls[0]["parameters"] == selected_params
    assert result["final_model_params"] == selected_params
    assert result["final_model_source"] == "optuna"
    assert result["final_selection_method"] == "pareto"
    assert result["pareto_selected_trial"] == 4


@pytest.mark.parametrize(
    (
        "time_budget",
        "expected_flaml_budget",
        "expected_overrun_margin",
        "expected_final_reserve",
    ),
    [
        (10, 6.0, 2.0, 1.0),
        (20, 12.0, 4.0, 2.0),
    ],
)
def test_baseline_mode_uses_flaml_final_selection(
    monkeypatch: pytest.MonkeyPatch,
    time_budget: int,
    expected_flaml_budget: float,
    expected_overrun_margin: float,
    expected_final_reserve: float,
) -> None:
    fit_arguments: list[dict[str, object]] = []
    final_fit_arguments: list[dict[str, object]] = []
    events: list[str] = []
    clock = SimpleNamespace(now=0.0)

    class RecordingAutoML(_FakeAutoML):
        best_estimator = "lgbm"
        best_config = {"n_estimators": 7}

        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            return super().fit(x_train, y_train, **kwargs)

    class NoOpCollector:
        def start(self) -> None:
            pass

        def checkpoint(self):
            return trainer_module.RunTelemetry.unavailable()

        def stop(self):
            return trainer_module.RunTelemetry.unavailable()

    class FinalModel:
        def predict(self, features):
            if set(features.index) == validation_indices:
                events.append("final_validation_predict")
            else:
                assert set(features.index) == test_indices
                assert events[-1] == "test_transform"
                events.append("test_predict")
            return [0] * len(features)

    split_trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=time_budget,
        algorithm_mode="baseline",
    )
    split = split_trainer._split_data()
    validation_indices = set(split[1].index)
    test_indices = set(split[2].index)
    test_features_seen: list[object] = []
    original_preprocessor = trainer_module.DataPreprocessor
    original_metric = trainer_module.calculate_metric

    class RecordingPreprocessor(original_preprocessor):
        def transform(self, features):
            if set(features.index) == test_indices:
                events.append("test_transform")
                test_features_seen.extend(features.index)
            return super().transform(features)

    def recording_metric(actual, predicted, task):
        if events and events[-1] == "final_validation_predict":
            assert actual is split[4]
            assert actual is not split[5]
            events.append("final_validation_metric")
        if actual is split[5]:
            events.append("test_metric")
        return original_metric(actual, predicted, task)

    def final_refit(**kwargs):
        events.append("final_refit")
        final_fit_arguments.append(kwargs)
        clock.now += 0.5
        return FinalModel()

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "DataPreprocessor", RecordingPreprocessor)
    monkeypatch.setattr(trainer_module, "calculate_metric", recording_metric)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", RecordingAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")
    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        lambda **kwargs: pytest.fail("Baseline mode must not run Optuna."),
    )
    monkeypatch.setattr(
        trainer_module,
        "analyze_pareto_candidates",
        lambda *args, **kwargs: pytest.fail(
            "Baseline mode must not run Pareto analysis."
        ),
    )
    monkeypatch.setattr(
        trainer_module,
        "select_pareto_candidate",
        lambda *args, **kwargs: pytest.fail(
            "Baseline mode must not select a Pareto candidate."
        ),
    )
    monkeypatch.setattr(trainer_module, "fit_final_model", final_refit)
    monkeypatch.setattr(split_trainer, "_split_data", lambda: split)

    result = split_trainer.train()

    assert result["final_selection_method"] == "flaml"
    assert result["final_model_source"] == "flaml"
    assert "pareto_analysis" not in result
    assert fit_arguments[0]["time_budget"] == pytest.approx(
        expected_flaml_budget
    )
    assert fit_arguments[0]["time_budget"] > 0.0
    assert result["flaml_overrun_margin_seconds"] == pytest.approx(
        expected_overrun_margin
    )
    assert result["final_training_reserve_seconds"] == pytest.approx(
        expected_final_reserve
    )
    assert result["training_mode"] == "baseline"
    assert result["optuna_trial_limit"] == 0
    assert result["optuna_stop_reason"] == "disabled_by_configuration"
    assert len(final_fit_arguments) == 1
    assert final_fit_arguments[0]["best_estimator"] == "lightgbm"
    assert final_fit_arguments[0]["parameters"] == {"n_estimators": 7}
    assert final_fit_arguments[0]["deadline"] == pytest.approx(
        float(time_budget)
    )
    assert final_fit_arguments[0]["y_train"] is split[3]
    assert len(final_fit_arguments[0]["x_train"]) == len(split[0])
    assert "x_test" not in final_fit_arguments[0]
    assert "y_test" not in final_fit_arguments[0]
    pd.testing.assert_frame_equal(
        final_fit_arguments[0]["x_train"],
        split_trainer._preprocessor.transform(split[0]),
    )
    assert events.index("final_refit") < events.index("test_transform")
    assert events.index("final_refit") < events.index("final_validation_predict")
    assert events.index("final_validation_metric") < events.index("test_transform")
    assert events.index("test_transform") < events.index("test_predict")
    assert events.index("test_predict") < events.index("test_metric")
    assert test_features_seen == list(split[2].index)
    assert result["final_training_time"] == pytest.approx(0.5)
    expected_validation_score = original_metric(
        split[4],
        [0] * len(split[4]),
        "classification",
    )
    assert result["final_refit_validation_score"] == pytest.approx(
        expected_validation_score
    )
    assert result["validation_score"] == pytest.approx(
        expected_validation_score
    )
    assert result["training_compute_time"] == pytest.approx(0.5)
    assert result["training_compute_time"] <= result["time_budget"]
    assert result["budget_exceeded"] is False


def test_held_out_evaluation_counts_toward_global_training_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    trainer = AutoMLTrainer(
    	_classification_data(),
    	target_column="target",
    	time_budget=10,
    	algorithm_mode="baseline",
    )
    split = trainer._split_data()
    test_indices = set(split[2].index)
    y_test = split[5]
    monkeypatch.setattr(trainer, "_split_data", lambda: split)
    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    class NoOpCollector:
    	def start(self) -> None:
    		pass

    	def checkpoint(self) -> trainer_module.RunTelemetry:
    		return trainer_module.RunTelemetry.unavailable()

    	def stop(self) -> trainer_module.RunTelemetry:
    		return trainer_module.RunTelemetry.unavailable()

    class TimedPreprocessor(DataPreprocessor):
    	def transform(self, features):
    		if set(features.index) == test_indices:
    			clock.now += 1.0
    		return super().transform(features)

    class TimedAutoML(_FakeAutoML):
    	def fit(self, x_train, y_train, **kwargs):
    		super().fit(x_train, y_train, **kwargs)
    		clock.now += 8.0
    		return self

    	def predict(self, features):
    		if set(features.index) == test_indices:
    			clock.now += 1.0
    		return super().predict(features)

    class TimedFinalModel:
    	def predict(self, features):
    	    if set(features.index) == test_indices:
    	        clock.now += 1.0
    	    return [0] * len(features)

    def timed_final_refit(**kwargs):
    	clock.now += 0.5
    	return TimedFinalModel()

    def timed_metric(actual, predicted, task):
    	if actual is y_test:
    		clock.now += 1.0
    	return original_metric(actual, predicted, task)

    original_metric = trainer_module.calculate_metric
    monkeypatch.setattr(trainer_module, "calculate_metric", timed_metric)
    monkeypatch.setattr(trainer_module, "DataPreprocessor", TimedPreprocessor)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", TimedAutoML)
    monkeypatch.setattr(trainer_module, "fit_final_model", timed_final_refit)

    result = trainer.train()

    assert result["training_compute_time"] == pytest.approx(11.5)
    assert result["held_out_evaluation_time"] == pytest.approx(3.0)
    assert result["total_elapsed_time"] == pytest.approx(11.5)
    assert result["budget_status"] == "fit_completed_after_deadline"
    assert result["budget_exceeded"] is True


@pytest.mark.parametrize(
    (
        "time_budget",
        "expected_flaml_budget",
        "expected_final_reserve",
        "expected_post_training_reserve",
    ),
    [
        (30, 16.75, 3.0, 4.5),
        (90, 74.25, 5.0, 5.0),
        (120, 104.25, 5.0, 5.0),
    ],
)
def test_baseline_overrun_margin_protects_refit_window_before_held_out_test(
    monkeypatch: pytest.MonkeyPatch,
    time_budget: int,
    expected_flaml_budget: float,
    expected_final_reserve: float,
    expected_post_training_reserve: float,
) -> None:
    clock = SimpleNamespace(now=0.0)
    events: list[str] = []
    fit_arguments: list[dict[str, object]] = []
    refit_arguments: list[dict[str, object]] = []
    validation_indices: set[object] = set()
    test_indices: set[object] = set()

    class NoOpCollector:
        def start(self) -> None:
            pass

        def checkpoint(self):
            return trainer_module.RunTelemetry.unavailable()

        def stop(self):
            return trainer_module.RunTelemetry.unavailable()

    class SlowAutoML(_FakeAutoML):
        best_estimator = "lgbm"
        best_config = {"n_estimators": 7}

        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            super().fit(x_train, y_train, **kwargs)
            clock.now += 20.0
            events.append("flaml_search")
            return self

        def predict(self, features):
            assert set(features.index) != test_indices
            clock.now += 1.0
            return super().predict(features)

    class FinalModel:
        def predict(self, features):
            feature_indices = set(features.index)
            if feature_indices == validation_indices:
                events.append("final_validation_predict")
            else:
                assert feature_indices == test_indices
                assert events[-1] == "test_transform"
                events.append("test_predict")
            return [0] * len(features)

    def final_refit(**kwargs):
        events.append("final_refit")
        refit_arguments.append(kwargs)
        clock.now += 2.0
        return FinalModel()

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", SlowAutoML)
    monkeypatch.setattr(trainer_module, "fit_final_model", final_refit)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=time_budget,
        algorithm_mode="baseline",
    )
    split = trainer._split_data()
    validation_indices = set(split[1].index)
    test_indices = set(split[2].index)
    original_preprocessor = trainer_module.DataPreprocessor

    class RecordingPreprocessor(original_preprocessor):
        def transform(self, features):
            if set(features.index) == test_indices:
                events.append("test_transform")
                clock.now += 1.0
            return super().transform(features)

    monkeypatch.setattr(trainer_module, "DataPreprocessor", RecordingPreprocessor)

    result = trainer.train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(expected_flaml_budget)
    assert result["flaml_overrun_margin_seconds"] == pytest.approx(
        min(
            trainer_module.BASELINE_FLAML_OVERRUN_MARGIN_MAX_SECONDS,
            time_budget * trainer_module.BASELINE_FLAML_OVERRUN_MARGIN_FRACTION,
        )
    )
    assert result["final_training_reserve_seconds"] == pytest.approx(
        expected_final_reserve
    )
    assert result["post_training_reserve_seconds"] == pytest.approx(
        expected_post_training_reserve
    )
    assert fit_arguments[0]["time_budget"] == pytest.approx(
        time_budget
        - expected_final_reserve
        - expected_post_training_reserve
        - trainer_module.PARETO_SELECTION_RESERVE_SECONDS
        - trainer_module.COMPLETE_RESULT_SEARCH_SAFETY_MARGIN_SECONDS
        - result["flaml_overrun_margin_seconds"]
    )
    assert clock.now == pytest.approx(24.0)
    assert result["time_budget"] == time_budget
    assert result["total_budget"] == time_budget
    assert result["training_compute_time"] == pytest.approx(24.0)
    assert result["final_training_time"] == pytest.approx(2.0)
    assert result["held_out_evaluation_time"] == pytest.approx(1.0)
    assert result["training_compute_time"] <= result["time_budget"]
    assert len(refit_arguments) == 1
    assert refit_arguments[0]["deadline"] == pytest.approx(float(time_budget))
    assert "x_test" not in refit_arguments[0]
    assert "y_test" not in refit_arguments[0]
    assert events.index("flaml_search") < events.index("final_refit")
    assert events.index("final_refit") < events.index("test_transform")
    assert events.count("test_transform") == 1
    assert events.index("final_validation_predict") < events.index(
        "test_transform"
    )
    assert events.index("test_transform") < events.index("test_predict")
    assert result["budget_exceeded"] is False


@pytest.mark.parametrize(
    (
        "time_budget",
        "expected_flaml_budget",
        "expected_optuna_timeout",
        "optuna_elapsed",
        "expected_training_compute_time",
    ),
    [
        (10, 7.0, 1.75, 0.4, 6.95),
        (30, 3.0, 15.75, 2.5, 9.05),
        (45, 15.75, 28.75, 2.5, 9.05),
        (60, 36.0, 43.25, 2.5, 9.05),
        (90, 54.0, 73.25, 2.5, 9.05),
        (120, 72.0, 103.25, 2.5, 9.05),
    ],
)
def test_contribution_search_and_final_refit_share_requested_budget(
    monkeypatch: pytest.MonkeyPatch,
    time_budget: int,
    expected_flaml_budget: float,
    expected_optuna_timeout: float,
    optuna_elapsed: float,
    expected_training_compute_time: float,
) -> None:
    clock = SimpleNamespace(now=0.0)
    fit_arguments: list[dict[str, object]] = []
    optuna_arguments: list[dict[str, object]] = []
    refit_start_times: list[float] = []

    class NoOpCollector:
    	def start(self) -> None:
    		pass

    	def checkpoint(self) -> trainer_module.RunTelemetry:
    		return trainer_module.RunTelemetry.unavailable()

    	def stop(self) -> trainer_module.RunTelemetry:
    		return trainer_module.RunTelemetry.unavailable()

    class TimedAutoML(_FakeAutoML):
    	best_estimator = "lgbm"

    	def fit(self, x_train, y_train, **kwargs):
    		fit_arguments.append(kwargs)
    		super().fit(x_train, y_train, **kwargs)
    		clock.now += 6.0
    		return self

    def fake_tune(**kwargs):
    	optuna_arguments.append(kwargs)
    	clock.now += optuna_elapsed
    	return {
    		"optuna_status": "completed",
    		"optuna_best_score": 0.75,
    		"optuna_best_params": {"n_estimators": 100},
    		"optuna_n_trials": 1,
    		"optuna_completed_trials": 1,
    		"optuna_pruned_trials": 0,
    		"optuna_failed_trials": 0,
    		"optuna_time": optuna_elapsed,
    		"optuna_best_trial": 0,
    		"optuna_budget_status": "fit_completed_after_optuna_deadline",
    		"optuna_budget_exceeded": True,
    		"optuna_budget_exceeded_reason": (
    			"An Optuna fidelity-stage operation crossed the Optuna deadline."
    		),
    		"optuna_trials": [
    			{
    				"trial_number": 0,
    				"state": "COMPLETE",
    				"status": "completed",
    				"params": {"n_estimators": 100},
    				"stage_durations": {"high": 0.1},
    				"stage_history": [
    					{
    						"trial_number": 0,
    						"model_family": "lightgbm",
    						"task_type": "classification",
    						"fidelity": "high",
    						"resource": {
    							"parameter": "n_estimators",
    							"allocated": 100,
    							"maximum": 100,
    						},
    						"validation_score": 0.75,
    						"quality_metric": "accuracy",
    						"data_split_id": kwargs["data_split_id"],
    						"energy_wh": 0.2,
    						"energy_status": "calculated",
    						"energy_source": "windows_emi_v2",
    						"energy_scope": "Intel RAPL package domain",
    						"energy_method": "validated package counter delta converted to Wh",
    						"energy_measurement_type": "measured",
    						"measurement_boundary": "one fidelity stage",
    						"promotion_decision": "completed_at_high",
    						"budget_status": "within_budget",
    						"deadline_crossed": False,
    					}
    				],
    			},
    			{
    				"trial_number": 1,
    				"state": "PRUNED",
    				"status": "budget_limited",
    				"fidelity_reached": "medium",
    				"params": {"n_estimators": 50},
    				"stage_durations": {"low": 0.05, "medium": 0.1},
    				"stage_history": [
    					{
    						"trial_number": 1,
    						"model_family": "lightgbm",
    						"task_type": "classification",
    						"fidelity": "medium",
    						"resource": {
    							"parameter": "n_estimators",
    							"allocated": 50,
    							"maximum": 100,
    						},
    						"validation_score": 0.8,
    						"quality_metric": "accuracy",
    						"data_split_id": kwargs["data_split_id"],
    						"energy_wh": 0.1,
    						"energy_status": "calculated",
    						"energy_source": "windows_emi_v2",
    						"energy_scope": "Intel RAPL package domain",
    						"energy_method": "validated package counter delta converted to Wh",
    						"energy_measurement_type": "measured",
    						"measurement_boundary": "one fidelity stage",
    						"promotion_decision": "budget_limited_before_high",
    						"budget_status": "deadline_reached_before_stage",
    						"deadline_crossed": False,
    					}
    				],
    			},
    		],
    	}

    original_analyze = trainer_module.analyze_pareto_candidates

    def timed_pareto_analysis(*args, **kwargs):
    	clock.now += 0.05
    	return original_analyze(*args, **kwargs)

    class FinalModel:
    	def predict(self, features):
    		return [0] * len(features)

    def fake_final_fit(**kwargs):
    	refit_start_times.append(clock.now)
    	clock.now += 0.5
    	return FinalModel()

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", TimedAutoML)
    monkeypatch.setattr(trainer_module, "tune_selected_model", fake_tune)
    monkeypatch.setattr(
    	trainer_module,
    	"analyze_pareto_candidates",
    	timed_pareto_analysis,
    )
    monkeypatch.setattr(trainer_module, "fit_final_model", fake_final_fit)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_N_TRIALS", "1")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    result = AutoMLTrainer(
    	_classification_data(),
    	target_column="target",
    	time_budget=time_budget,
    ).train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(expected_flaml_budget)
    assert fit_arguments[0].get("estimator_list") == (
        ["lgbm"]
        if expected_flaml_budget
        < trainer_module.MINIMUM_FULL_FAMILY_FLAML_BUDGET_SECONDS
        else None
    )
    assert optuna_arguments[0]["timeout"] == pytest.approx(expected_optuna_timeout)
    assert optuna_arguments[0]["n_trials"] == 1
    reserve = max(0.25, min(5.0, time_budget * 0.1))
    post_training_reserve = (
        min(
            trainer_module.POST_TRAINING_RESERVE_MAX_SECONDS,
            max(
                trainer_module.COMPLETE_RESULT_POST_TRAINING_RESERVE_MIN_SECONDS,
                time_budget
                * trainer_module.COMPLETE_RESULT_POST_TRAINING_RESERVE_FRACTION,
            ),
        )
        if time_budget >= trainer_module.MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
        else max(0.5, min(5.0, time_budget * 0.1))
    )
    assert optuna_arguments[0]["deadline"] == pytest.approx(
        time_budget
        - reserve
        - post_training_reserve
        - 0.25
        - (
            trainer_module.COMPLETE_RESULT_SEARCH_SAFETY_MARGIN_SECONDS
            if time_budget >= trainer_module.MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
            else 0.0
        )
    )
    assert result["flaml_overrun_margin_seconds"] == pytest.approx(
        min(
            trainer_module.BASELINE_FLAML_OVERRUN_MARGIN_MAX_SECONDS,
            time_budget * trainer_module.BASELINE_FLAML_OVERRUN_MARGIN_FRACTION,
        )
        if time_budget >= trainer_module.MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
        else 0.0
    )
    assert result["optuna_minimum_candidate_reserve_seconds"] == pytest.approx(
        trainer_module.COMPLETE_RESULT_OPTUNA_CANDIDATE_RESERVE_SECONDS
        if time_budget >= trainer_module.MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
        else 0.0
    )
    assert result["time_budget"] == time_budget
    assert result["final_training_time"] == pytest.approx(0.5)
    assert result["training_compute_time"] == pytest.approx(
        expected_training_compute_time
    )
    assert result["training_compute_time"] <= result["time_budget"]
    assert result["budget_exceeded"] is False
    assert result["final_model_source"] == "optuna"
    assert result["final_selection_method"] == "pareto"
    assert result["pareto_selected_trial"] == 0
    assert result["pareto_candidate_count"] == 1
    assert result["pareto_frontier_size"] == 1
    assert result["pareto_selected_energy_wh"] == pytest.approx(0.2)
    assert result["pareto_selected_carbon_gco2e"] == pytest.approx(0.08)
    assert result["pareto_analysis"]["methodology"]["selection_objective"] == "carbon"
    assert result["test_score"] == pytest.approx(0.5)
    assert isinstance(result["cpu_usage"], float)
    assert isinstance(result["ram_usage"], float)
    assert (
        result["pareto_analysis"]["methodology"]["held_out_test_used"]
        is False
    )
    assert result["optuna_budget_exceeded"] is True
    assert result["optuna_budget_status"] == "fit_completed_after_optuna_deadline"
    assert result["optuna_budget_exceeded_reason"] == (
        "An Optuna fidelity-stage operation crossed the Optuna deadline."
    )
    assert refit_start_times == pytest.approx([6.45 if time_budget == 10 else 8.55])


@pytest.mark.parametrize(
    ("final_clock_time", "deadline_reached"),
    [(9.9, False), (10.0, True)],
)
def test_insufficient_final_refit_budget_fails_contribution_selection(
    monkeypatch: pytest.MonkeyPatch,
    final_clock_time: float,
    deadline_reached: bool,
) -> None:
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    def advance_after_search(**kwargs):
        clock.now = final_clock_time
        return {
            "optuna_status": "completed",
            "optuna_best_score": 1.0,
            "optuna_best_params": {"resource": "optuna"},
            "optuna_n_trials": 1,
            "optuna_completed_trials": 1,
            "optuna_pruned_trials": 0,
            "optuna_failed_trials": 0,
            "optuna_time": 0.1,
            "optuna_best_trial": 0,
            "optuna_budget_exceeded": True,
            "optuna_trials": [
                {
                    "trial_number": 0,
                    "state": "COMPLETE",
                    "status": "completed",
                    "params": {"resource": "pareto"},
                    "stage_durations": {"high": 0.05},
                    "stage_history": [
                        {
                            "trial_number": 0,
                            "model_family": "lightgbm",
                            "task_type": "classification",
                            "fidelity": "high",
                            "resource": {
                                "parameter": "n_estimators",
                                "allocated": 100,
                                "maximum": 100,
                            },
                            "validation_score": 1.0,
                            "quality_metric": "accuracy",
                            "data_split_id": kwargs["data_split_id"],
                            "energy_wh": 0.0,
                            "energy_status": "calculated",
                            "energy_source": "windows_emi_v2",
                            "energy_scope": "Intel RAPL package domain",
                            "energy_method": "validated package counter delta converted to Wh",
                            "energy_measurement_type": "measured",
                            "measurement_boundary": "one fidelity stage",
                            "promotion_decision": "completed_at_high",
                            "budget_status": "within_budget",
                            "deadline_crossed": False,
                        }
                    ],
                }
            ],
        }

    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        advance_after_search,
    )
    monkeypatch.setattr(
        trainer_module,
        "fit_final_model",
        lambda **kwargs: pytest.fail("Final refit must be skipped without its reserve"),
    )
    monkeypatch.setattr(
        trainer_module.time,
        "monotonic",
        lambda: clock.now,
    )

    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
    )
    with pytest.raises(
        trainer_module.BudgetLimitedTrainingError,
        match="selected_candidate_refit_budget_insufficient",
    ):
        trainer.train()
    assert trainer.failure_diagnostic is not None
    assert trainer.failure_diagnostic["deadline_reached"] is deadline_reached
    assert trainer.failure_diagnostic["held_out_test_metric"] is None
    assert trainer.failure_diagnostic["diagnostic_type"] == "FAILURE DIAGNOSTIC"


def test_global_deadline_prevents_search_when_no_finalization_reserve_remains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Telemetry setup consumes the global deadline and prevents starting search."""
    clock = SimpleNamespace(now=0.0)
    fit_arguments: list[dict[str, object]] = []

    class SlowTelemetryCollector:
        def start(self) -> None:
            clock.now += 5.0

        def stop(self):
            return trainer_module.RunTelemetry.unavailable()

    class RecordingAutoML(_FakeAutoML):
        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            return super().fit(x_train, y_train, **kwargs)

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        trainer_module,
        "RunTelemetryCollector",
        SlowTelemetryCollector,
    )
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(trainer_module, "AutoML", RecordingAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "2")
    monkeypatch.setenv("OPTUNA_N_TRIALS", "20")
    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        lambda **kwargs: pytest.fail("Optuna must not run with insufficient budget"),
    )

    with pytest.raises(
        trainer_module.BudgetLimitedTrainingError,
        match="global_deadline_prevented_model_production",
    ):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            time_budget=1,
        ).train()

    assert fit_arguments == []


def test_budget_limited_search_refits_flaml_and_returns_complete_truthful_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkpoints = iter(
    	[
    		_energy_result(0.0),
    		_energy_result(0.2),
    		_energy_result(0.0),
    		_energy_result(0.3),
    	]
    )
    final_fit_calls: list[dict[str, object]] = []

    class TelemetryCollector:
    	def start(self) -> None:
    		pass

    	def checkpoint(self) -> trainer_module.RunTelemetry:
    		return next(checkpoints)

    	def stop(self) -> trainer_module.RunTelemetry:
    		return _energy_result(0.8)

    class FinalModel:
    	def predict(self, features):
    		return [0] * len(features)

    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", TelemetryCollector)
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(
    	trainer_module,
    	"tune_selected_model",
    	lambda **kwargs: {
    		"optuna_status": "budget_limited",
    		"optuna_budget_status": "deadline_reached_before_stage",
    		"optuna_n_trials": 0,
    		"optuna_completed_trials": 0,
    		"optuna_pruned_trials": 0,
    		"optuna_failed_trials": 0,
    		"optuna_trials": [],
    	},
    )

    def fit_final_model(**kwargs):
    	final_fit_calls.append(kwargs)
    	return FinalModel()

    monkeypatch.setattr(trainer_module, "fit_final_model", fit_final_model)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    trainer = AutoMLTrainer(
    	_classification_data(),
    	target_column="target",
    	time_budget=30,
    )
    result = trainer.train()

    assert len(final_fit_calls) == 1
    assert final_fit_calls[0]["best_estimator"] == "lightgbm"
    assert "x_test" not in final_fit_calls[0]
    assert "y_test" not in final_fit_calls[0]
    assert result["final_model_source"] == "flaml"
    assert result["final_selection_method"] == "flaml_budget_constrained"
    assert result["optuna_status"] == "budget_limited"
    assert result["validation_score"] is not None
    assert result["test_score"] is not None
    assert result["cpu_usage"] is not None
    assert result["ram_usage"] is not None
    assert result["resource_telemetry"].energy_wh == 0.8
    assert result["carbon"]["run_level"]["carbon_gco2e"] == pytest.approx(0.32)
    assert result["final_refit_energy"]["energy_wh"] == 0.3
    assert result["carbon"]["final_refit"]["carbon_gco2e"] == pytest.approx(0.12)
    assert result["comparison"]["pareto"]["available"] is False
    assert result["comparison"]["pareto"]["frontier_size"] == 0
    flaml_candidate = result["comparison"]["candidates"][0]
    assert flaml_candidate["source"] == "flaml"
    assert flaml_candidate["selected"] is True
    assert flaml_candidate["pareto_eligible"] is None
    assert flaml_candidate["energy_wh"] is None
    assert flaml_candidate["carbon_gco2e"] is None
    assert result["comparison"]["summary"]["budget_remaining"] is not None
    assert result["training_budget_definition"].startswith("Global request wall time")


def test_thirty_second_plan_reserves_time_for_a_pareto_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    fit_arguments: list[dict[str, object]] = []
    optuna_arguments: list[dict[str, object]] = []
    final_fit_arguments: list[dict[str, object]] = []

    class NoOpCollector:
        def start(self) -> None:
            pass

        def checkpoint(self):
            return trainer_module.RunTelemetry.unavailable()

        def stop(self):
            return trainer_module.RunTelemetry.unavailable()

    class TimedAutoML(_FakeAutoML):
        best_estimator = "lgbm"

        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            super().fit(x_train, y_train, **kwargs)
            clock.now += 12.0
            return self

    class FinalModel:
        def predict(self, features):
            return [0] * len(features)

    def fit_final_model(**kwargs):
        final_fit_arguments.append(kwargs)
        clock.now += 0.75
        return FinalModel()

    def run_one_candidate(**kwargs):
        optuna_arguments.append(kwargs)
        clock.now += 3.0
        return {
            "optuna_status": "completed",
            "optuna_best_score": 0.8,
            "optuna_best_params": {"n_estimators": 100},
            "optuna_n_trials": 1,
            "optuna_completed_trials": 1,
            "optuna_pruned_trials": 0,
            "optuna_failed_trials": 0,
            "optuna_time": 3.0,
            "optuna_best_trial": 0,
            "optuna_required_final_time_seconds": 3.0,
            "optuna_budget_status": "within_optuna_deadline",
            "optuna_budget_exceeded": False,
            "optuna_trials": [
                {
                    "trial_number": 0,
                    "state": "COMPLETE",
                    "status": "completed",
                    "params": {"n_estimators": 100},
                    "stage_durations": {"high": 0.1},
                    "stage_history": [
                        {
                            "trial_number": 0,
                            "model_family": "lightgbm",
                            "task_type": "classification",
                            "fidelity": "high",
                            "resource": {
                                "parameter": "n_estimators",
                                "allocated": 100,
                                "maximum": 100,
                            },
                            "validation_score": 0.8,
                            "quality_metric": "accuracy",
                            "data_split_id": kwargs["data_split_id"],
                            "energy_wh": 0.2,
                            "energy_status": "calculated",
                            "energy_source": "windows_emi_v2",
                            "energy_scope": "Intel RAPL package domain",
                            "energy_method": "validated package counter delta converted to Wh",
                            "energy_measurement_type": "measured",
                            "measurement_boundary": "one fidelity stage",
                            "promotion_decision": "completed_at_high",
                            "budget_status": "within_budget",
                            "deadline_crossed": False,
                        }
                    ],
                }
            ],
        }

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", TimedAutoML)
    monkeypatch.setattr(trainer_module, "fit_final_model", fit_final_model)
    monkeypatch.setattr(trainer_module, "tune_selected_model", run_one_candidate)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "2")
    monkeypatch.setenv("OPTUNA_N_TRIALS", "20")

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=30,
    ).train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(3.0)
    assert fit_arguments[0]["estimator_list"] == ["lgbm"]
    assert optuna_arguments[0]["timeout"] == pytest.approx(9.75)
    assert optuna_arguments[0]["n_trials"] == 20
    assert optuna_arguments[0]["expected_trial_count"] == 4
    assert len(final_fit_arguments) == 1
    assert final_fit_arguments[0]["best_estimator"] == "lgbm"
    assert final_fit_arguments[0]["deadline"] == 30.0
    assert result["final_model_source"] == "optuna"
    assert result["final_selection_method"] == "pareto"
    assert result["optuna_status"] == "completed"
    assert result["optuna_n_trials"] == 1
    assert result["optuna_completed_trials"] >= 1
    assert result["pareto_candidate_count"] == 1
    assert result["pareto_frontier_size"] == 1
    assert result["pareto_selected_trial"] == 0
    assert result["pareto_selected_energy_wh"] == pytest.approx(0.2)
    assert result["pareto_selected_carbon_gco2e"] == pytest.approx(0.08)
    assert result["validation_score"] is not None
    assert result["test_score"] is not None
    assert result["final_training_time"] == pytest.approx(0.75)
    assert result["training_compute_time"] == pytest.approx(15.75)
    assert result["training_compute_time"] < result["time_budget"]
    assert result["post_training_reserve_seconds"] == pytest.approx(4.5)
    assert result["comparison"]["pareto"]["available"] is True
    assert (
        result["pareto_analysis"]["methodology"]["held_out_test_used"]
        is False
    )
    optuna_candidate = next(
        candidate
        for candidate in result["comparison"]["candidates"]
        if candidate["source"] == "optuna"
    )
    assert optuna_candidate["energy_wh"] == pytest.approx(0.2)
    assert optuna_candidate["carbon_gco2e"] == pytest.approx(0.08)


def test_budget_constrained_path_does_not_start_refit_without_global_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    final_fit_calls: list[dict[str, object]] = []

    class NoOpCollector:
    	def start(self) -> None:
    		pass

    	def checkpoint(self) -> trainer_module.RunTelemetry:
    		return trainer_module.RunTelemetry.unavailable()

    	def stop(self) -> trainer_module.RunTelemetry:
    		return trainer_module.RunTelemetry.unavailable()

    def stop_search(**kwargs):
    	clock.now = 8.1
    	return {
    		"optuna_status": "budget_limited",
    		"optuna_budget_status": "deadline_reached_before_stage",
    		"optuna_n_trials": 0,
    		"optuna_completed_trials": 0,
    		"optuna_pruned_trials": 0,
    		"optuna_failed_trials": 0,
    		"optuna_trials": [],
    	}

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(trainer_module, "tune_selected_model", stop_search)
    monkeypatch.setattr(
    	trainer_module,
    	"fit_final_model",
    	lambda **kwargs: final_fit_calls.append(kwargs),
    )
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    with pytest.raises(
    	trainer_module.BudgetLimitedTrainingError,
    	match="budget_constrained_model_refit_budget_insufficient",
    ):
    	AutoMLTrainer(
    		_classification_data(),
    		target_column="target",
    		time_budget=10,
    	).train()

    assert final_fit_calls == []


def test_telemetry_setup_counts_toward_global_training_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=20.0)
    fit_arguments: list[dict[str, object]] = []

    class SlowTelemetryCollector:
        def start(self) -> None:
            clock.now += 4.0

        def stop(self):
            return trainer_module.RunTelemetry.unavailable()

    class RecordingAutoML(_FakeAutoML):
        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            return super().fit(x_train, y_train, **kwargs)

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        trainer_module,
        "RunTelemetryCollector",
        SlowTelemetryCollector,
    )
    monkeypatch.setattr(trainer_module, "AutoML", RecordingAutoML)
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    result = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
        algorithm_mode="baseline",
    ).train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(2.0)
    assert result["total_elapsed_time"] == pytest.approx(4.0)
    assert result["training_compute_time"] == pytest.approx(4.0)
    assert result["training_time"] == pytest.approx(4.0)
    assert result["budget_status"] == "within_budget"
    assert result["budget_exceeded"] is False


def test_disabled_optuna_configuration_normalizes_and_refits_flaml_extra_trees(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Baseline final refit converts FLAML parameters without reusing its fitted model."""
    from sklearn.ensemble import ExtraTreesClassifier

    flaml_fitted_model = RandomForestClassifier(n_estimators=1)
    flaml_configuration = {
        "n_estimators": 4,
        "max_features": 1.0,
        "max_leaves": 5,
    }

    class ExtraTreesAutoML(_FakeAutoML):
        best_estimator = "extra_tree"
        best_config = flaml_configuration
        model = flaml_fitted_model

    actual_fit_final_model = trainer_module.fit_final_model
    monkeypatch.setattr(ExtraTreesAutoML, "best_estimator", "extra_tree")
    monkeypatch.setattr(ExtraTreesAutoML, "best_config", flaml_configuration)
    monkeypatch.setattr(ExtraTreesAutoML, "model", flaml_fitted_model)
    monkeypatch.setattr(trainer_module, "AutoML", ExtraTreesAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")
    final_fit_calls: list[dict[str, object]] = []

    def fake_final_fit(**kwargs):
        final_fit_calls.append(kwargs)
        return actual_fit_final_model(**kwargs)

    monkeypatch.setattr(
        trainer_module,
        "tune_selected_model",
        lambda **kwargs: pytest.fail("Optuna must be disabled by configuration"),
    )
    monkeypatch.setattr(trainer_module, "fit_final_model", fake_final_fit)

    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        algorithm_mode="baseline",
    )
    result = trainer.train()

    assert result["optuna_enabled"] is False
    assert result["optuna_status"] == "disabled_by_configuration"
    assert result["optuna_n_trials"] == 0
    assert result["best_model_name"] == "extra_tree"
    assert result["final_model_name"] == "extra_tree"
    assert result["final_model_params"] == {
        "n_estimators": 4,
        "max_features": 1.0,
        "max_leaf_nodes": 5,
    }
    assert len(final_fit_calls) == 1
    assert final_fit_calls[0]["best_estimator"] == "extra_trees"
    assert final_fit_calls[0]["parameters"] == result["final_model_params"]
    assert isinstance(final_fit_calls[0]["parameters"], dict)
    assert "max_leaves" not in final_fit_calls[0]["parameters"]
    assert isinstance(trainer._trained_model.estimator, ExtraTreesClassifier)
    assert trainer._trained_model.estimator is not flaml_fitted_model
    assert flaml_configuration == {
        "n_estimators": 4,
        "max_features": 1.0,
        "max_leaves": 5,
    }
    assert result["final_training_time"] >= 0.0
    assert result["training_compute_time"] <= result["time_budget"]


@pytest.mark.parametrize(
    ("family", "task_type", "parameters", "expected_max_leaf_nodes"),
    [
        ("extra_trees", "classification", {"n_estimators": 4, "max_leaves": 7}, 7),
        ("extra_trees", "regression", {"n_estimators": 4, "max_leaves": 9}, 9),
        ("random_forest", "classification", {"n_estimators": 4, "max_leaves": 11}, 11),
        (
        	"random_forest",
        	"regression",
        	{"n_estimators": 4, "max_leaves": 13, "criterion": "squared_error"},
        	13,
        ),
    ],
)
def test_flaml_tree_parameters_normalize_for_sklearn_constructors(
    family: str,
    task_type: str,
    parameters: dict[str, object],
    expected_max_leaf_nodes: int,
) -> None:
    original_parameters = dict(parameters)
    normalized = optimizer_module.normalize_flaml_parameters(
        family,
        parameters,
        task_type,
    )
    estimator = optimizer_module._create_estimator(
        family,
        task_type,
        normalized,
        random_seed=42,
        early_stopping=False,
    )

    assert estimator.get_params()["max_leaf_nodes"] == expected_max_leaf_nodes
    assert "max_leaves" not in estimator.get_params()
    assert parameters == original_parameters
    if task_type == "regression":
        assert "criterion" not in normalized


def test_flaml_lightgbm_parameters_normalize_log_max_bin() -> None:
    parameters = {
        "n_estimators": 4,
        "num_leaves": 8,
        "log_max_bin": 8,
        "FLAML_sample_size": 100,
    }
    normalized = optimizer_module.normalize_flaml_parameters(
        "lightgbm",
        parameters,
        "classification",
    )
    estimator = optimizer_module._create_estimator(
        "lightgbm",
        "classification",
        normalized,
        random_seed=42,
        early_stopping=False,
    )

    assert normalized["max_bin"] == 255
    assert "log_max_bin" not in normalized
    assert "FLAML_sample_size" not in normalized
    assert estimator.get_params()["max_bin"] == 255
    assert parameters["log_max_bin"] == 8
    assert parameters["FLAML_sample_size"] == 100


def test_flaml_parameter_normalization_preserves_optuna_native_parameters() -> None:
    optuna_parameters = {
        "n_estimators": 100,
        "max_depth": 8,
        "max_features": 0.75,
    }

    normalized = optimizer_module.normalize_flaml_parameters(
        "extra_trees",
        optuna_parameters,
        "classification",
    )

    assert normalized == optuna_parameters
    assert optuna_parameters == {
        "n_estimators": 100,
        "max_depth": 8,
        "max_features": 0.75,
    }


def test_baseline_insufficient_refit_budget_fails_without_flaml_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    fit_arguments: list[dict[str, object]] = []

    class TimedAutoML(_FakeAutoML):
        best_estimator = "lgbm"

        def fit(self, x_train, y_train, **kwargs):
            fit_arguments.append(kwargs)
            super().fit(x_train, y_train, **kwargs)
            clock.now += 9.5
            return self

    class NoOpCollector:
        def start(self) -> None:
            pass

        def checkpoint(self):
            return trainer_module.RunTelemetry.unavailable()

        def stop(self):
            return trainer_module.RunTelemetry.unavailable()

    monkeypatch.setattr(trainer_module.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(trainer_module, "RunTelemetryCollector", NoOpCollector)
    monkeypatch.setattr(trainer_module, "AutoML", TimedAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")
    monkeypatch.setattr(
        trainer_module,
        "fit_final_model",
        lambda **kwargs: pytest.fail(
            "The baseline must not skip the configured final-refit reserve."
        ),
    )

    with pytest.raises(
        trainer_module.BudgetLimitedTrainingError,
        match="global_deadline_prevented_model_production",
    ):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            time_budget=10,
            algorithm_mode="baseline",
        ).train()

    assert fit_arguments[0]["time_budget"] == pytest.approx(6.0)


def test_baseline_refit_failure_does_not_evaluate_flaml_fitted_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted_flaml_model = object()
    test_metrics: list[object] = []
    original_metric = trainer_module.calculate_metric

    class RecordingAutoML(_FakeAutoML):
        best_estimator = "lgbm"
        model = fitted_flaml_model

    def record_metric(actual, predicted, task):
        if actual is split[5]:
            test_metrics.append(actual)
        return original_metric(actual, predicted, task)

    monkeypatch.setattr(trainer_module, "AutoML", RecordingAutoML)
    monkeypatch.setattr(trainer_module, "calculate_metric", record_metric)
    monkeypatch.setenv("OPTUNA_ENABLED", "false")

    def fail_final_refit(**kwargs):
        raise TimeoutError("final refit exceeded its deadline")

    monkeypatch.setattr(trainer_module, "fit_final_model", fail_final_refit)
    trainer = AutoMLTrainer(
        _classification_data(),
        target_column="target",
        time_budget=10,
        algorithm_mode="baseline",
    )
    split = trainer._split_data()
    monkeypatch.setattr(trainer, "_split_data", lambda: split)

    with pytest.raises(
        RuntimeError,
        match="Baseline final refit failed for FLAML-selected model family",
    ):
        trainer.train()

    assert trainer._trained_model is fitted_flaml_model
    assert test_metrics == []


def test_optuna_error_fails_contribution_selection_without_flaml_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tuning failure must not silently select the FLAML model in contribution mode."""
    monkeypatch.setattr(_FakeAutoML, "best_estimator", "lgbm")
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setenv("OPTUNA_ENABLED", "true")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "0")

    def fail_tuning(**kwargs):
        raise RuntimeError("tuner unavailable")

    monkeypatch.setattr(trainer_module, "tune_selected_model", fail_tuning)
    with pytest.raises(
        RuntimeError,
        match="Contribution-mode Pareto selection failed: Optuna search failed",
    ):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            time_budget=10,
        ).train()


def _optimizer_data(task_type: str):
    data = _classification_data() if task_type == "classification" else _regression_data()
    x_train = data.iloc[:16].drop(columns=["target"])
    x_validation = data.iloc[16:18].drop(columns=["target"])
    preprocessor = DataPreprocessor().fit(x_train)
    return (
        preprocessor.transform(x_train),
        preprocessor.transform(x_validation),
        data.iloc[:16]["target"],
        data.iloc[16:18]["target"],
    )


class _FakeTelemetrySession:
    def __init__(
        self,
        unavailable_checkpoints: set[int] | None = None,
        energy_values: dict[int, float] | None = None,
    ) -> None:
        self.checkpoint_count = 0
        self.unavailable_checkpoints = unavailable_checkpoints or set()
        self.energy_values = energy_values or {}

    def checkpoint(self):
        self.checkpoint_count += 1
        if (
            self.checkpoint_count % 2 == 1
            or self.checkpoint_count in self.unavailable_checkpoints
        ):
            return trainer_module.RunTelemetry.unavailable()
        return trainer_module.RunTelemetry(
            energy_wh=self.energy_values.get(
                self.checkpoint_count,
                self.checkpoint_count / 100,
            ),
            energy_status="estimated",
            energy_source="calibrated_process_cpu",
            energy_scope="process-attributed CPU energy (calibrated estimate)",
            energy_method="test calibration; CPU-time based; Wh",
        )


def test_trainer_passes_its_shared_telemetry_session_to_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeCollector:
        summary = trainer_module.RunTelemetry.unavailable()

        def start(self) -> None:
            pass

        def stop(self):
            return self.summary

    collector = FakeCollector()
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        trainer_module,
        "RunTelemetryCollector",
        lambda: collector,
    )
    trainer = AutoMLTrainer(_classification_data(), "target")

    def fake_workflow(
        workflow_started_at,
        telemetry_collector,
        training_clock,
    ):
        captured["collector"] = telemetry_collector
        captured["training_clock"] = training_clock
        return {}

    monkeypatch.setattr(trainer, "_train_workflow", fake_workflow)
    result = trainer.train()

    assert captured["collector"] is collector
    assert isinstance(captured["training_clock"], trainer_module._TrainingBudgetClock)
    assert result["resource_telemetry"] is trainer.telemetry_summary


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_optuna_optimizes_both_task_types_and_returns_serializable_history(
    task_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data(task_type)
    telemetry_session = _FakeTelemetrySession()
    monkeypatch.setattr(
        optimizer_core,
        "RunTelemetryCollector",
        lambda: pytest.fail("Optuna stages must reuse the shared telemetry session."),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: (
            DummyClassifier(strategy="most_frequent")
            if task == "classification"
            else DummyRegressor(strategy="mean")
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type=task_type,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=2,
        telemetry_collector=telemetry_session,
    )

    assert result["optuna_status"] == "completed"
    assert result["optuna_n_trials"] == 2
    assert result["optuna_completed_trials"] == 2
    assert result["optuna_failed_trials"] == 0
    assert result["optuna_best_params"]
    assert result["optuna_best_score"] is not None
    assert telemetry_session.checkpoint_count == 12
    assert result["optuna_trials"][0]["trial_energy_wh"] == pytest.approx(0.12)
    assert [
        stage["fidelity"] for stage in result["optuna_trials"][0]["stage_history"]
    ] == ["low", "medium", "high"]
    assert all(
        {
            "energy_wh",
            "energy_status",
            "energy_source",
            "energy_scope",
            "energy_method",
        } <= stage.keys()
        for stage in result["optuna_trials"][0]["stage_history"]
    )
    assert result["optuna_trials"][0]["fidelity_reached"] == "high"
    assert set(result["optuna_trials"][0]["validation_scores"]) == {
        "low",
        "medium",
        "high",
    }
    assert (
        result["optuna_trials"][0]["resources"]["low"]["allocated"]
        < result["optuna_trials"][0]["resources"]["medium"]["allocated"]
        < result["optuna_trials"][0]["resources"]["high"]["allocated"]
    )
    assert result["optuna_best_trial"] in {0, 1}
    assert all({"trial_number", "state", "score", "duration", "params"} <= trial.keys()
               for trial in result["optuna_trials"])


@pytest.mark.parametrize("task_type", ["classification", "regression"])
def test_optuna_continues_fast_pruned_trials_until_safe_deadline(
    task_type: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data(task_type)
    original_suggest = optimizer_core._suggest_parameters
    score_values = iter([0.9, 0.9, 0.9, *([0.1] * 40)])

    def suggest_with_startup_cost(trial, family, current_task):
        clock.now += 0.003
        return original_suggest(trial, family, current_task)

    class CheckpointingTelemetry:
        def checkpoint(self):
            clock.now += 0.005
            return _energy_result(0.0)

    def create_estimator(family, current_task, parameters, seed, early_stopping):
        return (
            DummyClassifier(strategy="most_frequent")
            if current_task == "classification"
            else DummyRegressor(strategy="mean")
        )

    def timed_fit(estimator, family, x, y, x_val, y_val):
        clock.now += 0.02
        estimator.fit(x, y)

    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        optimizer_core,
        "_suggest_parameters",
        suggest_with_startup_cost,
    )
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        create_estimator,
    )
    monkeypatch.setattr(optimizer_core, "_fit_candidate", timed_fit)
    monkeypatch.setattr(
        optimizer_core,
        "calculate_metric",
        lambda *args: next(score_values),
    )

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type=task_type,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=0.4,
        deadline=0.4,
        overall_deadline=0.7,
        final_training_reserve=0.2,
        post_search_reserve_seconds=0.1,
        n_trials=20,
        expected_trial_count=1,
        telemetry_collector=CheckpointingTelemetry(),
    )

    assert result["optuna_n_trials"] > 1
    assert result["optuna_n_trials"] < result["optuna_trial_limit"]
    assert result["optuna_completed_trials"] >= 1
    assert result["optuna_pruned_trials"] > 0
    assert result["optuna_stop_reason"] == (
        "insufficient_safe_time_for_next_candidate"
    )
    assert clock.now <= result["optuna_post_search_deadline_monotonic"]
    assert 0.7 - clock.now >= 0.2 + 0.1


def test_slow_candidate_stops_before_consuming_refit_and_post_training_reserves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    fit_fidelities: list[str] = []

    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )

    def slow_low_fit(estimator, family, x, y, x_val, y_val):
        fit_fidelities.append("low")
        clock.now += 0.18
        estimator.fit(x, y)

    monkeypatch.setattr(optimizer_core, "_fit_candidate", slow_low_fit)
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=0.3,
        deadline=0.3,
        overall_deadline=0.7,
        final_training_reserve=0.2,
        post_search_reserve_seconds=0.1,
        n_trials=20,
        expected_trial_count=1,
    )

    assert fit_fidelities == ["low"]
    assert result["optuna_stop_reason"] == (
        "protected_reserve_blocked_promotion"
    )
    assert 0.7 - clock.now >= 0.2 + 0.1
    assert result["optuna_post_search_deadline_exceeded"] is False


def test_optuna_continues_after_failed_trial_and_reports_actual_stop_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    fit_count = 0

    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )

    def fail_first_fit(estimator, family, x, y, x_val, y_val):
        nonlocal fit_count
        fit_count += 1
        if fit_count == 1:
            raise ValueError("simulated failed candidate")
        estimator.fit(x, y)

    monkeypatch.setattr(optimizer_core, "_fit_candidate", fail_first_fit)
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=2,
    )

    assert result["optuna_n_trials"] == 2
    assert result["optuna_failed_trials"] == 1
    assert result["optuna_completed_trials"] == 1
    assert result["optuna_trial_limit"] == 2
    assert result["optuna_stop_reason"] == "trial_limit_reached"
    json.dumps(result, allow_nan=False)


def test_unavailable_stage_energy_does_not_create_a_trial_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    telemetry_session = _FakeTelemetrySession(
        unavailable_checkpoints={4},
        energy_values={2: 0.0},
    )
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.9)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=1,
        telemetry_collector=telemetry_session,
    )

    trial = result["optuna_trials"][0]
    assert trial["stage_history"][0]["energy_wh"] == 0.0
    assert trial["stage_history"][0]["energy_status"] == "estimated"
    assert trial["stage_history"][1]["energy_wh"] is None
    assert trial["stage_history"][1]["energy_status"] == "unavailable"
    assert trial["trial_energy_wh"] is None
    assert trial["score"] == 0.9


def test_optimizer_reuses_preprocessed_features_for_search_and_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optimizer tuning/refit consume prepared features without fitting preprocessing."""
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")

    def unexpected_fit(self, X, y=None):
        pytest.fail("The optimizer must not fit a preprocessor")

    monkeypatch.setattr(DataPreprocessor, "fit", unexpected_fit)
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=1,
    )
    final_model = optimizer_module.fit_final_model(
        best_estimator="lgbm",
        task_type="classification",
        parameters={},
        x_train=x_train,
        y_train=y_train,
    )

    assert result["optuna_status"] == "completed"
    assert len(final_model.predict(x_validation)) == len(x_validation)


def test_optuna_timeout_stops_before_maximum_trials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )

    def slow_fit(estimator, family, x, y, x_val, y_val):
        time.sleep(0.03)
        estimator.fit(x, y)

    monkeypatch.setattr(optimizer_core, "_fit_candidate", slow_fit)
    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=0.05,
        n_trials=10,
    )

    assert result["optuna_n_trials"] < 10
    assert result["optuna_time"] < 1.0


@pytest.mark.parametrize(
    ("family", "resource_parameter"),
    sorted(optimizer_module.TRAINING_RESOURCE_PARAMETERS.items()),
)
def test_fidelity_levels_allocate_distinct_model_resources(
    family: str,
    resource_parameter: str,
) -> None:
    parameters = {resource_parameter: 200, "max_depth": 4}

    low, low_metadata = optimizer_module._parameters_at_fidelity(
        parameters,
        family,
        "low",
    )
    medium, medium_metadata = optimizer_module._parameters_at_fidelity(
        parameters,
        family,
        "medium",
    )
    high, high_metadata = optimizer_module._parameters_at_fidelity(
        parameters,
        family,
        "high",
    )

    assert low[resource_parameter] < medium[resource_parameter] < high[resource_parameter]
    assert [
        low_metadata["allocated"],
        medium_metadata["allocated"],
        high_metadata["allocated"],
    ] == [50, 100, 200]
    assert parameters[resource_parameter] == 200


def test_xgboost_resource_usage_separates_executed_rounds_and_best_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("regression")

    class FakeBooster:
        def __init__(self, rounds: int) -> None:
            self.rounds = rounds

        def num_boosted_rounds(self) -> int:
            return self.rounds

    class FakeXGBoostEstimator:
        def __init__(self, parameters: dict[str, object]) -> None:
            self.best_iteration = 1
            self.rounds = int(parameters["n_estimators"])

        def get_params(self, deep: bool = False) -> dict[str, object]:
            return {"early_stopping_rounds": 20}

        def get_booster(self) -> FakeBooster:
            return FakeBooster(self.rounds)

        def predict(self, features):
            return [0.0] * len(features)

    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: (
            FakeXGBoostEstimator(parameters)
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: None,
    )
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)

    result = tune_selected_model(
        best_estimator="xgboost",
        task_type="regression",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=1,
    )

    stages = result["optuna_trials"][0]["stage_history"]
    assert [stage["fidelity"] for stage in stages] == [
        "low",
        "medium",
        "high",
    ]
    assert stages[0]["promotion_decision"] == "promoted_to_medium"
    assert stages[1]["promotion_decision"] == "promoted_to_high"
    assert result["optuna_trials"][0]["promotion_decision"] == "completed_at_high"
    for stage in stages:
        resource = stage["resource"]
        assert stage["estimator_early_stopping"]["enabled"] is True
        assert stage["estimator_early_stopping"]["fit_parameters"][
            "stopping_rounds"
        ] == 20
        assert resource["best_iteration"] == 1
        assert resource["actual_resource_consumed"] == resource["allocated"]
        assert resource["used"] == resource["allocated"]
        assert resource["used"] > resource["best_iteration"] + 1
        assert stage["actual_resource_consumed"] == resource["used"]
        assert stage["resource_saved"] == (
            resource["maximum"] - resource["used"]
        )


def test_xgboost_resource_usage_is_unavailable_without_round_count_api() -> None:
    estimator = SimpleNamespace(
        best_iteration=3,
        get_booster=lambda: SimpleNamespace(),
    )

    assert optimizer_fidelity._best_training_iteration(
        estimator,
        "xgboost",
    ) == 3
    assert optimizer_module._used_training_resource(
        estimator,
        "xgboost",
    ) is None

    summary = optimizer_module._summarize_multifidelity_trials(
        [
            {
                "status": "completed",
                "fidelity_reached": "high",
                "stage_history": [
                    {
                        "potential_full_fidelity_resource": 100,
                        "actual_resource_consumed": None,
                        "resource_saved": None,
                    }
                ],
            }
        ]
    )
    assert summary["multifidelity_actual_resource_consumed"] is None
    assert summary["multifidelity_estimated_resource_saved"] is None
    assert summary["multifidelity_potential_full_fidelity_resource"] == 100

    invalid_count_estimator = SimpleNamespace(
        get_booster=lambda: SimpleNamespace(
            num_boosted_rounds=lambda: "unknown",
        )
    )
    assert optimizer_module._used_training_resource(
        invalid_count_estimator,
        "xgboost",
    ) is None


def test_non_xgboost_resource_usage_prefers_executed_iteration_count() -> None:
    lightgbm_estimator = SimpleNamespace(
        best_iteration_=6,
        n_estimators_=10,
    )
    sgd_estimator = SimpleNamespace(n_iter_=7)

    assert optimizer_fidelity._best_training_iteration(
        lightgbm_estimator,
        "lightgbm",
    ) == 6
    assert optimizer_module._used_training_resource(
        lightgbm_estimator,
        "lightgbm",
    ) == 10
    assert optimizer_module._used_training_resource(
        sgd_estimator,
        "sgd",
    ) == 7


def test_observed_resource_savings_and_promotion_summary_are_consistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")

    def create_estimator(family, task, parameters, seed, early_stopping):
        estimator = DummyClassifier(strategy="most_frequent")
        estimator.n_estimators_ = parameters["n_estimators"]
        return estimator

    monkeypatch.setattr(optimizer_core, "_create_estimator", create_estimator)
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.9)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=1,
    )
    trial = result["optuna_trials"][0]

    for stage in trial["stage_history"]:
        resource = stage["resource"]
        assert stage["potential_full_fidelity_resource"] == resource["maximum"]
        assert stage["actual_resource_consumed"] == resource["allocated"]
        assert stage["resource_saved"] == resource["maximum"] - resource["allocated"]

    summary = optimizer_module._summarize_multifidelity_trials(
        result["optuna_trials"]
    )
    assert summary["multifidelity_promoted_candidates"] == 1.0
    assert summary["multifidelity_stopped_candidates"] == 0.0
    assert summary["multifidelity_candidate_stop_rate"] == 0.0
    assert summary["multifidelity_estimated_resource_saved"] == sum(
        stage["resource_saved"] for stage in trial["stage_history"]
    )
    assert optimizer_module._summarize_multifidelity_trials([])[
        "multifidelity_estimated_resource_saved"
    ] is None


def test_median_promotion_rule_promotes_promising_scores_and_ties() -> None:
    assert optimizer_module.should_promote(0.8, [])
    assert optimizer_module.should_promote(0.8, [0.8, 0.6])
    assert not optimizer_module.should_promote(0.4, [0.8, 0.6])


@pytest.mark.parametrize(
    ("task_type", "actual", "better_predictions", "worse_predictions"),
    [
        ("classification", [0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0]),
        ("regression", [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0], [3.0, 2.0, 1.0, 0.0]),
    ],
)
def test_promotion_uses_higher_accuracy_or_r2_as_better(
    task_type: str,
    actual: list[int] | list[float],
    better_predictions: list[int] | list[float],
    worse_predictions: list[int] | list[float],
) -> None:
    better_score = trainer_module.calculate_metric(
        actual,
        better_predictions,
        task_type,
    )
    worse_score = trainer_module.calculate_metric(
        actual,
        worse_predictions,
        task_type,
    )

    assert better_score > worse_score
    assert optimizer_module.should_promote(better_score, [0.5])
    assert not optimizer_module.should_promote(worse_score, [0.5])


def test_promotion_tolerance_and_insufficient_history_are_explicit() -> None:
    tolerance = optimizer_module.PROMOTION_TOLERANCE

    assert optimizer_module.should_promote(0.5 - tolerance / 2, [0.5])
    assert not optimizer_module.should_promote(0.5 - 2 * tolerance, [0.5])
    assert optimizer_module.should_promote(0.1, [0.9], minimum_history=2)
    assert optimizer_module.should_promote(0.1, [])


def test_poor_trial_stops_after_low_fidelity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    telemetry_session = _FakeTelemetrySession()
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    scores = iter([1.0, 1.0, 1.0, 0.0])
    monkeypatch.setattr(
        optimizer_core,
        "calculate_metric",
        lambda *args: next(scores),
    )

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=2,
        telemetry_collector=telemetry_session,
    )

    assert result["optuna_trials"][0]["status"] == "completed"
    assert result["optuna_trials"][1]["status"] == "pruned"
    assert result["optuna_trials"][1]["fidelity_reached"] == "low"
    assert result["optuna_trials"][1]["promotion_decision"] == "stopped_below_low_median"
    assert set(result["optuna_trials"][1]["validation_scores"]) == {"low"}
    assert [stage["fidelity"] for stage in result["optuna_trials"][1]["stage_history"]] == ["low"]
    assert result["optuna_trials"][1]["trial_energy_wh"] == pytest.approx(0.08)


def test_trial_promoted_to_medium_then_stops_at_medium(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    telemetry_session = _FakeTelemetrySession()
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    scores = iter([0.5, 0.5, 0.5, 0.6, 0.4])
    monkeypatch.setattr(
        optimizer_core,
        "calculate_metric",
        lambda *args: next(scores),
    )

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=2,
        telemetry_collector=telemetry_session,
    )

    first_trial, second_trial = result["optuna_trials"]
    assert first_trial["stage_history"][0]["promotion_decision"] == "promoted_to_medium"
    assert first_trial["stage_history"][1]["promotion_decision"] == "promoted_to_high"
    assert first_trial["fidelity_reached"] == "high"
    assert second_trial["fidelity_reached"] == "medium"
    assert second_trial["promotion_decision"] == "stopped_below_medium_median"
    assert set(second_trial["validation_scores"]) == {"low", "medium"}
    assert [stage["fidelity"] for stage in second_trial["stage_history"]] == [
        "low",
        "medium",
    ]
    assert second_trial["trial_energy_wh"] == pytest.approx(0.18)


def test_budget_exhaustion_prevents_starting_next_fidelity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    fit_calls: list[int] = []

    def slow_fit(estimator, family, x, y, x_val, y_val):
        fit_calls.append(1)
        clock.now += 0.03
        estimator.fit(x, y)

    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(optimizer_core, "_fit_candidate", slow_fit)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=0.04,
        n_trials=1,
    )

    assert len(fit_calls) == 1
    assert result["optuna_trials"][0]["status"] == "budget_limited"
    assert result["optuna_trials"][0]["fidelity_reached"] == "low"
    assert "medium" not in result["optuna_trials"][0]["validation_scores"]


def test_promotion_stop_preserves_time_for_history_selection_and_refit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    fit_durations = iter([0.01, 0.01, 0.10, 0.01, 0.10])
    fit_fidelities: list[int] = []
    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )

    def timed_fit(estimator, family, x, y, x_val, y_val):
        fit_fidelities.append(1)
        clock.now += next(fit_durations)
        estimator.fit(x, y)

    monkeypatch.setattr(optimizer_core, "_fit_candidate", timed_fit)
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.9)
    energy = _energy_result(0.1)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=0.28,
        deadline=0.28,
        overall_deadline=0.58,
        final_training_reserve=0.25,
        post_search_reserve_seconds=0.05,
        n_trials=2,
        telemetry_checkpoint=lambda: (energy, True),
    )

    complete_trials = [
        trial for trial in result["optuna_trials"] if trial["status"] == "completed"
    ]
    budget_limited_trials = [
        trial for trial in result["optuna_trials"] if trial["status"] == "budget_limited"
    ]
    assert len(fit_fidelities) == 5
    assert len(complete_trials) == 1
    assert complete_trials[0]["fidelity_reached"] == "high"
    assert len(budget_limited_trials) == 1
    assert budget_limited_trials[0]["fidelity_reached"] == "medium"
    assert budget_limited_trials[0]["promotion_decision"] == "budget_limited_before_high"
    assert result["optuna_post_search_deadline_exceeded"] is False
    assert result["optuna_post_search_deadline_monotonic"] == pytest.approx(0.28)
    assert clock.now <= result["optuna_post_search_deadline_monotonic"]
    assert 0.58 - clock.now >= result["optuna_required_final_time_seconds"]


def test_optuna_checkpoint_time_counts_toward_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    checkpoint_count = 0
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")

    def telemetry_checkpoint() -> tuple[trainer_module.RunTelemetry, bool]:
        nonlocal checkpoint_count
        clock.now += 0.6
        checkpoint_count += 1
        return _energy_result(0.0), True

    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
        	strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.9)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=3.0,
        deadline=3.0,
        n_trials=1,
        telemetry_checkpoint=telemetry_checkpoint,
    )

    assert checkpoint_count == 5
    assert clock.now == pytest.approx(3.0)
    assert result["optuna_trials"][0]["fidelity_reached"] == "medium"
    assert result["optuna_trials"][0]["status"] == "budget_limited"
    assert result["optuna_budget_exceeded"] is False


def test_unobserved_high_fidelity_uses_configured_refit_reserve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data(
        "classification"
    )
    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        optimizer_core,
        "_suggest_parameters",
        lambda *args: {"n_estimators": 100},
    )

    def create_estimator(family, task, parameters, seed, early_stopping):
        estimator = DummyClassifier(strategy="most_frequent")
        estimator.n_estimators = parameters["n_estimators"]
        return estimator

    def timed_fit(estimator, family, x, y, x_val, y_val):
        clock.now += estimator.n_estimators / 100 * 0.2
        estimator.fit(x, y)
        estimator.n_estimators_ = estimator.n_estimators

    monkeypatch.setattr(optimizer_core, "_create_estimator", create_estimator)
    monkeypatch.setattr(optimizer_core, "_fit_candidate", timed_fit)
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.9)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=0.6,
        deadline=0.6,
        overall_deadline=0.75,
        final_training_reserve=0.1,
        post_search_reserve_seconds=0.05,
        n_trials=1,
    )

    trial = result["optuna_trials"][0]
    assert trial["status"] == "completed"
    assert trial["fidelity_reached"] == "high"
    assert result["optuna_required_final_time_seconds"] == pytest.approx(0.3)
    assert result["optuna_post_search_deadline_exceeded"] is False
    assert clock.now <= result["optuna_post_search_deadline_monotonic"]


def test_trial_history_stops_at_protected_refit_deadline(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	clock = SimpleNamespace(now=0.0)

	class EmptyStudy:
		def optimize(self, *args, **kwargs):
			clock.now = 0.5

		def get_trials(self, **kwargs):
			return []

	def slow_history(trials, family, **kwargs):
		clock.now += 0.1
		return []

	x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
	monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
	monkeypatch.setattr(
		optimizer_core.optuna,
		"create_study",
		lambda **kwargs: EmptyStudy(),
	)
	monkeypatch.setattr(optimizer_core, "_trial_history", slow_history)

	result = tune_selected_model(
		best_estimator="lgbm",
		task_type="classification",
		x_train=x_train,
		y_train=y_train,
		x_validation=x_validation,
		y_validation=y_validation,
		timeout=0.5,
		deadline=0.5,
		overall_deadline=0.75,
		final_training_reserve=0.25,
		n_trials=1,
	)

	assert result["optuna_post_search_deadline_exceeded"] is True
	assert result["optuna_post_search_deadline_monotonic"] == pytest.approx(0.5)
	assert result["optuna_required_final_time_seconds"] == pytest.approx(0.25)
	assert result["optuna_trials"] == []


def test_fidelity_fit_is_skipped_if_deadline_expires_before_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    fit_calls: list[bool] = []

    def create_estimator(family, task, parameters, seed, early_stopping):
        clock.now = 2.0
        return DummyClassifier(strategy="most_frequent")

    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(optimizer_core, "_create_estimator", create_estimator)
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda *args, **kwargs: fit_calls.append(True),
    )

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=1.0,
        deadline=1.0,
        n_trials=1,
    )

    trial = result["optuna_trials"][0]
    assert fit_calls == []
    assert trial["status"] == "budget_limited"
    assert trial["budget_status"] == "deadline_reached_before_stage"
    assert trial["stage_history"][0]["deadline_crossed"] is True
    assert "deadline_reached_before_low_fit" == trial["stop_reason"]
    assert result["optuna_budget_status"] == "deadline_reached_before_stage"
    assert result["optuna_budget_exceeded"] is False


def test_synchronous_fidelity_fit_overrun_is_recorded_and_stops_promotion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = SimpleNamespace(now=0.0)
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    fit_calls: list[bool] = []

    monkeypatch.setattr(optimizer_core.time, "monotonic", lambda: clock.now)
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )

    def complete_after_deadline(estimator, family, x, y, x_val, y_val):
        fit_calls.append(True)
        estimator.fit(x, y)
        clock.now = 2.0

    monkeypatch.setattr(optimizer_core, "_fit_candidate", complete_after_deadline)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=1.0,
        deadline=1.0,
        n_trials=3,
    )

    trial = result["optuna_trials"][0]
    assert fit_calls == [True]
    assert trial["status"] == "fit_completed_after_deadline"
    assert trial["budget_status"] == "fit_completed_after_deadline"
    assert trial["stage_history"][0]["deadline_crossed"] is True
    assert trial["stage_history"][0]["budget_status"] == "fit_completed_after_deadline"
    assert trial["stage_history"][0]["promotion_decision"] == "stopped_after_deadline"
    assert trial["promotion_decision"] == "stopped_after_deadline"
    assert set(trial["validation_scores"]) == {"low"}
    assert result["optuna_budget_exceeded"] is True
    assert result["optuna_budget_status"] == "fit_completed_after_optuna_deadline"
    assert trial["stage_history"][0]["trial_number"] == 0
    assert trial["stage_history"][0]["model_family"] == "lightgbm"


def test_all_poor_trials_return_a_valid_completed_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(
            strategy="most_frequent"
        ),
    )
    monkeypatch.setattr(
        optimizer_core,
        "_fit_candidate",
        lambda estimator, family, x, y, x_val, y_val: estimator.fit(x, y),
    )
    monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.0)

    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=5,
        n_trials=2,
    )

    assert result["optuna_status"] == "completed"
    assert result["optuna_best_score"] == 0.0
    assert result["optuna_best_params"]


def test_optuna_unsupported_model_and_zero_budget_are_reported() -> None:
    unsupported = tune_selected_model(
        best_estimator="future_flaml_model",
        task_type="classification",
        x_train=[],
        y_train=[],
        x_validation=[],
        y_validation=[],
        timeout=1,
    )
    insufficient = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=[],
        y_train=[],
        x_validation=[],
        y_validation=[],
        timeout=0,
    )

    assert unsupported["optuna_status"] == "unsupported_model"
    assert unsupported["optuna_n_trials"] == 0
    assert insufficient["optuna_status"] == "insufficient_budget"
    assert insufficient["optuna_n_trials"] == 0


def test_l1_logistic_is_rejected_for_regression() -> None:
    with pytest.raises(ValueError, match="only supports classification"):
        tune_selected_model(
            best_estimator="lrl1",
            task_type="regression",
            x_train=[],
            y_train=[],
            x_validation=[],
            y_validation=[],
            timeout=1,
        )


def test_optuna_failed_trials_are_retained_in_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x_train, x_validation, y_train, y_validation = _optimizer_data("classification")
    telemetry_session = _FakeTelemetrySession()
    monkeypatch.setattr(
        optimizer_core,
        "_create_estimator",
        lambda family, task, parameters, seed, early_stopping: DummyClassifier(),
    )

    def fail_fit(*args, **kwargs):
        raise ValueError("invalid trial parameters")

    monkeypatch.setattr(optimizer_core, "_fit_candidate", fail_fit)
    result = tune_selected_model(
        best_estimator="lgbm",
        task_type="classification",
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=2,
        n_trials=2,
        telemetry_collector=telemetry_session,
    )

    assert result["optuna_status"] == "failed"
    assert result["optuna_failed_trials"] == 2
    assert {trial["state"] for trial in result["optuna_trials"]} == {"FAIL"}
    assert result["optuna_trials"][0]["stage_history"][0]["energy_wh"] == pytest.approx(
        0.02
    )
    assert result["optuna_trials"][0]["trial_energy_wh"] == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("task_type", "expected_estimators"),
    [
        (
            "classification",
            {"lgbm", "rf", "xgboost", "extra_tree", "xgb_limitdepth", "sgd", "catboost", "lrl1"},
        ),
        (
            "regression",
            {"lgbm", "rf", "xgboost", "extra_tree", "xgb_limitdepth", "sgd", "catboost"},
        ),
    ],
)
def test_optuna_mapping_covers_installed_flaml_default_estimators(
    task_type: str,
    expected_estimators: set[str],
) -> None:
    """Every estimator in FLAML's actual non-Spark defaults has a tuning family."""
    estimator_list = task_factory(task_type).default_estimator_list("auto", False)

    assert set(estimator_list) == expected_estimators
    assert all(optimizer_module.model_family(name) is not None for name in estimator_list)


@pytest.mark.parametrize(
    ("flaml_estimator", "task_type"),
    [
        ("lgbm", "classification"),
        ("lgbm", "regression"),
        ("rf", "classification"),
        ("rf", "regression"),
        ("xgboost", "classification"),
        ("xgboost", "regression"),
        ("extra_tree", "classification"),
        ("extra_tree", "regression"),
        ("xgb_limitdepth", "classification"),
        ("xgb_limitdepth", "regression"),
        ("sgd", "classification"),
        ("sgd", "regression"),
        ("catboost", "classification"),
        ("catboost", "regression"),
        ("lrl1", "classification"),
    ],
)
def test_each_default_flaml_estimator_optimizes_and_refits(
    flaml_estimator: str,
    task_type: str,
) -> None:
    """Each configured estimator accepts its sampled parameters and completes a real trial."""
    row_count = 72
    features = pd.DataFrame(
        {
            "numeric": list(range(row_count)),
            "secondary": [float(index % 7) for index in range(row_count)],
            "category": [f"group_{index % 3}" for index in range(row_count)],
        }
    )
    if task_type == "classification":
        target = pd.Series(
            ["class_a" if index % 2 else "class_b" for index in range(row_count)]
        )
    else:
        target = pd.Series(
            [index * 0.4 + (index % 5) * 0.2 for index in range(row_count)]
        )
    x_train, x_validation, x_test = (
        features.iloc[:48],
        features.iloc[48:60],
        features.iloc[60:],
    )
    y_train, y_validation, y_test = (
        target.iloc[:48],
        target.iloc[48:60],
        target.iloc[60:],
    )
    preprocessor = DataPreprocessor().fit(x_train)
    x_train = preprocessor.transform(x_train)
    x_validation = preprocessor.transform(x_validation)
    x_test = preprocessor.transform(x_test)
    family = optimizer_module.model_family(flaml_estimator)
    assert family is not None

    study = optimizer_module.optuna.create_study()
    sampled_trial = study.ask()
    parameters = optimizer_module._suggest_parameters(
        sampled_trial,
        family,
        task_type,
    )
    candidate = optimizer_module._create_estimator(
        family,
        task_type,
        parameters,
        random_seed=42,
        early_stopping=True,
    )
    assert set(parameters) <= set(candidate.get_params())
    study.tell(sampled_trial, 0.0)

    result = tune_selected_model(
        best_estimator=flaml_estimator,
        task_type=task_type,
        x_train=x_train,
        y_train=y_train,
        x_validation=x_validation,
        y_validation=y_validation,
        timeout=12,
        n_trials=1,
    )

    assert result["optuna_status"] == "completed"
    assert result["optuna_model_family"] == family
    assert result["optuna_model_name"] == flaml_estimator
    assert result["optuna_completed_trials"] == 1
    assert result["optuna_failed_trials"] == 0
    assert result["optuna_best_params"]
    assert result["optuna_trials"][0]["model_family"] == family
    final_model = optimizer_module.fit_final_model(
        best_estimator=flaml_estimator,
        task_type=task_type,
        parameters=result["optuna_best_params"],
        x_train=x_train,
        y_train=y_train,
    )
    predictions = final_model.predict(x_test)
    assert len(predictions) == len(y_test)
    if task_type == "classification":
        assert set(predictions) <= set(target)
    assert result["optuna_best_score"] is not None


def test_optuna_configuration_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPTUNA_ENABLED", "false")
    monkeypatch.setenv("OPTUNA_N_TRIALS", "7")
    monkeypatch.setenv("OPTUNA_MIN_REMAINING_SECONDS", "1.5")

    assert OptunaConfig.from_environment() == OptunaConfig(
        enabled=False,
        n_trials=7,
        min_remaining_seconds=1.5,
    )

    monkeypatch.setenv("OPTUNA_N_TRIALS", "0")
    with pytest.raises(ValueError, match="OPTUNA_N_TRIALS"):
        OptunaConfig.from_environment()


def test_database_failure_does_not_skip_mlflow_logging(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A history storage error is surfaced after the independent MLflow attempt."""
    monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
    monkeypatch.setattr(trainer_module.AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path)
    monkeypatch.setattr(
        trainer_module.ExperimentLogger,
        "DEFAULT_LOG_PATH",
        tmp_path / "experiment_log.csv",
    )
    monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 20.0)
    monkeypatch.setattr(
        trainer_module.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=50.0),
    )
    mlflow_calls: list[dict[str, object]] = []

    def fail_database(record: dict[str, object]) -> bool:
        raise DatabasePersistenceError("database unavailable")

    monkeypatch.setattr(trainer_module, "save_experiment", fail_database)
    monkeypatch.setattr(
        trainer_module,
        "log_mlflow_run",
        lambda **kwargs: mlflow_calls.append(kwargs),
    )

    with pytest.raises(DatabasePersistenceError, match="database unavailable"):
        AutoMLTrainer(
            _classification_data(),
            target_column="target",
            algorithm_mode="baseline",
        ).run()

    assert len(mlflow_calls) == 1
