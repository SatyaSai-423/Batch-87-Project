"""Tests for future candidate-level quality and energy comparison contracts."""

import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

import automl.optimizer.core as optimizer_core
from automl.optimizer import (
	candidate_energy_comparison_issue,
	candidate_energy_records_comparable,
	tune_selected_model,
)
from automl.telemetry import RunTelemetry


def _candidate_record(**overrides: object) -> dict[str, object]:
	record: dict[str, object] = {
		"trial_number": 2,
		"model_family": "lightgbm",
		"task_type": "classification",
		"fidelity": "low",
		"resource": {"parameter": "n_estimators", "allocated": 25, "maximum": 100},
		"validation_score": 0.82,
		"quality_metric": "accuracy",
		"energy_wh": 0.4,
		"energy_status": "calculated",
		"energy_source": "windows_emi_v2",
		"energy_scope": "Intel RAPL package domain",
		"energy_method": "validated package counter delta converted to Wh",
		"energy_measurement_type": "measured",
		"measurement_boundary": "one fidelity stage",
		"data_split_id": "sha256:train-validation-split",
	}
	record.update(overrides)
	return record


def test_candidate_energy_record_is_eligible_when_contract_is_complete() -> None:
	assert candidate_energy_comparison_issue(_candidate_record()) is None


@pytest.mark.parametrize(
	("overrides", "reason"),
	[
		({"energy_status": "unavailable"}, "Energy status is unavailable."),
		({"energy_wh": None}, "Energy value is unavailable."),
		({"energy_wh": -0.1}, "Energy cannot be negative."),
		({"energy_wh": float("nan")}, "Energy must be a finite numeric value."),
		({"energy_wh": float("inf")}, "Energy must be a finite numeric value."),
	],
)
def test_invalid_or_unavailable_candidate_energy_is_ineligible(
	overrides: dict[str, object],
	reason: str,
) -> None:
	assert candidate_energy_comparison_issue(_candidate_record(**overrides)) == reason


def test_zero_energy_is_valid_and_measurement_types_remain_distinct() -> None:
	measured = _candidate_record(energy_wh=0.0)
	estimated = _candidate_record(
		energy_status="estimated",
		energy_source="calibrated_process_cpu",
		energy_scope="process-attributed CPU energy",
		energy_method="Calibration cal-1 (cpu-seconds-v1); CPU-time model",
		energy_measurement_type="estimated",
	)

	assert candidate_energy_comparison_issue(measured) is None
	assert measured["energy_wh"] == 0.0
	assert candidate_energy_comparison_issue(estimated) is None
	assert estimated["energy_measurement_type"] == "estimated"
	assert not candidate_energy_records_comparable(measured, estimated)


@pytest.mark.parametrize(
	"overrides",
	[
		{"energy_source": "calibrated_process_cpu"},
		{"energy_scope": "process-attributed CPU energy"},
		{"energy_method": "a different measurement method"},
	],
)
def test_energy_source_scope_or_method_mismatch_is_not_comparable(
	overrides: dict[str, object],
) -> None:
	assert candidate_energy_comparison_issue(_candidate_record(**overrides)) is None
	assert not candidate_energy_records_comparable(
		_candidate_record(),
		_candidate_record(**overrides),
	)


def test_stage_energy_records_include_calibration_failure_provenance(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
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
	monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)
	rapl_measurements = tuple(
		("windows_emi_v2", "Intel RAPL package", "calculated")
		for _ in range(6)
	)

	result = _run_optuna_with_energy_source(
		rapl_measurements,
		include_calibration_diagnostic=True,
	)

	stages = result["optuna_trials"][0]["stage_history"]
	assert stages
	for stage in stages:
		assert stage["energy_unavailable_source"] == "calibrated_process_cpu"
		assert "active calibration is missing" in stage["energy_unavailable_reason"]
		assert stage["energy_fallback_source"] == "windows_emi_v2"


def test_candidate_records_require_matching_fidelity_and_data_split() -> None:
	first = _candidate_record()

	assert not candidate_energy_records_comparable(
		first,
		_candidate_record(fidelity="medium"),
	)
	assert not candidate_energy_records_comparable(
		first,
		_candidate_record(data_split_id="sha256:another-split"),
	)


def _run_optuna_with_energy_source(
	energy_sources: tuple[tuple[str, str, str], ...],
	*,
	include_calibration_diagnostic: bool = False,
) -> dict[str, object]:
	x_train = pd.DataFrame({"feature": [0, 1, 2, 3]})
	y_train = pd.Series([0, 1, 0, 1])
	x_validation = pd.DataFrame({"feature": [4, 5]})
	y_validation = pd.Series([0, 1])

	class Telemetry:
		def __init__(self) -> None:
			self.calls = 0

		def checkpoint(self) -> RunTelemetry:
			source, scope, status = energy_sources[self.calls]
			self.calls += 1
			return RunTelemetry(
				energy_wh=0.2,
				energy_status=status,
				energy_source=source,
				energy_unavailable_source=(
					"calibrated_process_cpu"
					if include_calibration_diagnostic
					else None
				),
				energy_unavailable_reason=(
					"CalibrationDataError: active calibration is missing."
					if include_calibration_diagnostic
					else None
				),
				energy_fallback_source=(
					source if include_calibration_diagnostic else None
				),
				energy_scope=scope,
				energy_method=f"{source} deterministic test measurement",
			)

	return tune_selected_model(
		best_estimator="lgbm",
		task_type="classification",
		x_train=x_train,
		y_train=y_train,
		x_validation=x_validation,
		y_validation=y_validation,
		timeout=5,
		n_trials=1,
		random_seed=42,
		telemetry_collector=Telemetry(),
		data_split_id="sha256:fixed-test-split",
	)


def test_stage_energy_records_preserve_contract_and_reject_mixed_trial_total(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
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
	monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)
	energy_sources = (
		("windows_emi_v2", "Intel RAPL package", "calculated"),
		("windows_emi_v2", "Intel RAPL package", "calculated"),
		("calibrated_process_cpu", "process CPU", "estimated"),
		("calibrated_process_cpu", "process CPU", "estimated"),
		("windows_emi_v2", "Intel RAPL package", "calculated"),
		("windows_emi_v2", "Intel RAPL package", "calculated"),
	)

	result = _run_optuna_with_energy_source(energy_sources)
	trial = result["optuna_trials"][0]

	assert trial["status"] == "completed"
	assert trial["trial_energy_wh"] is None
	assert trial["trial_energy_aggregation_status"] == "incompatible_provenance"
	for stage in trial["stage_history"]:
		assert stage["task_type"] == "classification"
		assert stage["quality_metric"] == "accuracy"
		assert stage["data_split_id"] == "sha256:fixed-test-split"
		assert stage["measurement_boundary"]
		assert stage["energy_source"]
		assert stage["energy_scope"]
		assert stage["energy_method"]
		assert stage["energy_measurement_type"] in {"measured", "estimated"}
		assert candidate_energy_comparison_issue(stage) is None


def test_energy_values_do_not_change_optuna_promotion_or_selection(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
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
	monkeypatch.setattr(optimizer_core, "calculate_metric", lambda *args: 0.8)
	measured_source = tuple(
		("windows_emi_v2", "Intel RAPL package", "calculated")
		for _ in range(6)
	)
	estimated_source = tuple(
		("calibrated_process_cpu", "process CPU", "estimated")
		for _ in range(6)
	)

	measured_result = _run_optuna_with_energy_source(measured_source)
	estimated_result = _run_optuna_with_energy_source(estimated_source)
	measured_trial = measured_result["optuna_trials"][0]
	estimated_trial = estimated_result["optuna_trials"][0]

	assert measured_result["optuna_best_score"] == estimated_result["optuna_best_score"]
	assert measured_result["optuna_best_params"] == estimated_result["optuna_best_params"]
	assert measured_trial["status"] == estimated_trial["status"] == "completed"
	assert measured_trial["promotion_decisions"] == estimated_trial["promotion_decisions"]
