"""Tests for the canonical dashboard comparison contract."""

from __future__ import annotations

import json

import numpy as np
import pytest

from automl.optimizer import analyze_pareto_candidates, summarize_pareto_analysis
from automl.result_contract import build_comparison_payload, json_safe_value


def _stage(
	trial_number: int,
	*,
	fidelity: str,
	score: float,
	energy: float | None = None,
	status: str = "measured",
	promotion: str = "completed_at_high",
) -> dict[str, object]:
	return {
		"trial_number": trial_number,
		"model_family": "lightgbm",
		"task_type": "classification",
		"fidelity": fidelity,
		"resource": {
			"parameter": "n_estimators",
			"allocated": 100 if fidelity == "high" else 25,
			"maximum": 100,
		},
		"validation_score": score,
		"quality_metric": "accuracy",
		"energy_wh": energy,
		"energy_status": status if energy is not None else "unavailable",
		"energy_source": "windows_emi_v2" if energy is not None else "none",
		"energy_scope": "package domain" if energy is not None else "unavailable",
		"energy_method": "counter delta" if energy is not None else "unavailable",
		"energy_measurement_type": "measured" if energy is not None else "unavailable",
		"measurement_boundary": "one fidelity stage",
		"data_split_id": "sha256:validation-only-split",
		"duration": 0.4,
		"promotion_decision": promotion,
		"budget_status": "within_budget",
	}


def _base_result() -> dict[str, object]:
	return {
		"experiment_id": "EXP-0001",
		"run_id": "EXP-0001",
		"dataset_name": "iris",
		"dataset_hash": "sha256:dataset",
		"target_column": "target",
		"requested_task_type": "auto",
		"resolved_task_type": "classification",
		"task_type": "classification",
		"metric_used": "accuracy",
		"validation_score": 0.9,
		"flaml_selection_score": 0.9,
		"validation_metric": "accuracy",
		"test_score": 0.8,
		"score": 0.8,
		"test_metric": "accuracy",
		"best_model_name": "lgbm",
		"final_model_name": "lgbm",
		"final_model_family": "lightgbm",
		"final_model_source": "optuna",
		"final_model_params": {"n_estimators": 100},
		"final_selection_method": "pareto",
		"final_selection_objectives": [
			"validation_quality_max",
			"energy_wh_min",
		],
		"pareto_selected_trial": 2,
		"pareto_selected_fidelity": "high",
		"pareto_frontier_size": 1,
		"pareto_candidate_count": 2,
		"time_budget": 10,
		"training_compute_time": 8.0,
		"training_time": 8.0,
		"search_time": 5.0,
		"final_training_reserve_seconds": 1.0,
		"final_training_time": 0.75,
		"end_to_end_elapsed_time": 12.5,
		"budget_status": "within_budget",
		"budget_exceeded": False,
		"data_split_id": "sha256:validation-only-split",
		"random_seed": 42,
		"train_samples": 80,
		"validation_samples": 10,
		"test_samples": 10,
		"cpu_usage": 20.0,
		"ram_usage": 30.0,
		"resource_telemetry": {
			"energy_wh": 0.5,
			"energy_status": "estimated",
			"energy_source": "calibrated_process_cpu",
			"energy_scope": "current process",
			"energy_method": "calibrated",
			"cpu_utilization_percent": 45.0,
			"peak_memory_mb": 100.0,
		},
		"carbon": {
			"run_level": {
				"carbon_gco2e": 0.2,
				"carbon_unit": "gCO2e",
				"carbon_status": "calculated",
				"carbon_scope": "run_level",
				"carbon_intensity_value": 400.0,
				"carbon_intensity_unit": "gCO2e/kWh",
				"carbon_intensity_gco2e_per_kwh": 400.0,
				"carbon_intensity_source": "configured source",
				"calculation_method": "energy_kWh * intensity_gCO2e_per_kwh",
				"energy_status": "estimated",
				"energy_source": "calibrated_process_cpu",
			},
		},
		"optuna_model_family": "lightgbm",
		"optuna_model_name": "lgbm",
		"optuna_trials": [
			{
				"trial_number": 1,
				"state": "COMPLETE",
				"status": "completed",
				"model_family": "lightgbm",
				"duration": 1.0,
				"stage_history": [
					{
						**_stage(
							1,
							fidelity="high",
							score=0.8,
							energy=0.8,
						),
						"carbon": {
							"carbon_gco2e": 0.32,
							"carbon_unit": "gCO2e",
							"carbon_status": "calculated",
							"carbon_scope": "candidate_fidelity_stage",
							"carbon_intensity_value": 400.0,
							"carbon_intensity_unit": "gCO2e/kWh",
							"carbon_intensity_gco2e_per_kwh": 400.0,
							"carbon_intensity_source": "configured source",
							"calculation_method": "energy_kWh * intensity",
							"energy_status": "measured",
							"energy_source": "windows_emi_v2",
						},
					}
				],
			},
			{
				"trial_number": 2,
				"state": "COMPLETE",
				"status": "completed",
				"model_family": "lightgbm",
				"duration": 1.0,
				"stage_history": [
					{
						**_stage(
							2,
							fidelity="high",
							score=0.9,
							energy=0.5,
						),
						"carbon": {
							"carbon_gco2e": 0.2,
							"carbon_unit": "gCO2e",
							"carbon_status": "calculated",
							"carbon_scope": "candidate_fidelity_stage",
							"carbon_intensity_value": 400.0,
							"carbon_intensity_unit": "gCO2e/kWh",
							"carbon_intensity_gco2e_per_kwh": 400.0,
							"carbon_intensity_source": "configured source",
							"calculation_method": "energy_kWh * intensity",
							"energy_status": "measured",
							"energy_source": "windows_emi_v2",
						},
					}
				],
			},
		],
	}


def test_training_time_summary_prefers_canonical_compute_time() -> None:
	result = _base_result()
	result["training_compute_time"] = 8.0
	result["training_time"] = 8.2

	comparison = build_comparison_payload(result)

	assert comparison["summary"]["training_time"] == 8.0
	assert comparison["resources"]["training_time_seconds"] == 8.0


def test_comparison_contract_keeps_validation_candidates_separate_from_test() -> None:
	result = _base_result()
	result["resource_telemetry"].update(
		{
			"energy_unavailable_source": "calibrated_process_cpu",
			"energy_unavailable_reason": (
				"CalibrationDataError: Calibration record could not be read."
			),
			"energy_fallback_source": "windows_emi_v2",
		}
	)
	result["validation_score"] = 0.91
	result["final_refit_validation_score"] = 0.91
	result["pareto_selected_validation_score"] = 0.85
	analysis = analyze_pareto_candidates(result)
	result["pareto_analysis"] = summarize_pareto_analysis(analysis)

	payload = build_comparison_payload(result)
	summary = payload["summary"]
	candidates = payload["candidates"]

	assert summary["validation_score"] == 0.91
	assert summary["final_refit_validation_score"] == 0.91
	assert summary["pareto_selected_validation_score"] == 0.85
	assert summary["test_score"] == 0.8
	assert summary["metric_name"] == "accuracy"
	assert [candidate["validation_score"] for candidate in candidates] == [
		0.9,
		0.9,
		0.8,
	]
	assert all("test_score" not in candidate for candidate in candidates)
	selected_candidate = next(candidate for candidate in candidates if candidate["selected"])
	assert selected_candidate["candidate_id"] == "optuna:2:high"
	assert selected_candidate["model_family"] == "lightgbm"
	assert selected_candidate["estimator_name"] == "lgbm"
	assert selected_candidate["fidelity"] == "high"
	assert selected_candidate["status"] == "completed"
	assert selected_candidate["resource_allocation"]["allocated"] == 100
	assert selected_candidate["pareto_eligible"] is True
	assert selected_candidate["pareto_frontier"] is True
	assert selected_candidate["energy_wh"] == 0.5
	assert selected_candidate["energy_status"] == "measured"
	assert selected_candidate["carbon_gco2e"] == pytest.approx(0.2)
	assert selected_candidate["carbon_status"] == "calculated"
	assert selected_candidate["carbon_scope"] == "candidate_fidelity_stage"
	assert payload["resources"]["energy_unavailable_source"] == (
		"calibrated_process_cpu"
	)
	assert "could not be read" in payload["resources"]["energy_unavailable_reason"]
	assert payload["resources"]["energy_fallback_source"] == "windows_emi_v2"
	assert payload["resources"]["carbon_scope"] == "run_level"
	assert payload["carbon_accounting"]["run_level"]["carbon_scope"] == "run_level"
	assert payload["carbon_accounting"]["selected_candidate"] is None
	assert payload["pareto"]["selected_candidate_id"] == "optuna:2:high"
	assert payload["pareto"]["frontier_size"] == 1
	assert payload["candidate_ordering"].startswith("Display-only")


def test_final_refit_validation_score_is_not_reported_as_flaml_candidate() -> None:
	result = _base_result()
	result.pop("flaml_selection_score")
	result["validation_score"] = 0.91
	result["final_refit_validation_score"] = 0.91

	payload = build_comparison_payload(result)

	assert all(
		candidate["candidate_id"] != "flaml:selected"
		for candidate in payload["candidates"]
	)
	assert payload["summary"]["final_refit_validation_score"] == 0.91


@pytest.mark.parametrize(
	("energy_status", "energy_wh", "expected_measurement_type"),
	[
		("calculated", 0.5, "measured"),
		("measured", 0.5, "measured"),
		("estimated", 0.5, "estimated"),
		("unavailable", None, "unavailable"),
	],
)
def test_run_energy_measurement_type_follows_established_status_mapping(
	energy_status: str,
	energy_wh: float | None,
	expected_measurement_type: str,
) -> None:
	result = _base_result()
	result["resource_telemetry"] = {
		**result["resource_telemetry"],
		"energy_wh": energy_wh,
		"energy_status": energy_status,
	}

	payload = build_comparison_payload(result)

	assert payload["resources"]["energy_measurement_type"] == expected_measurement_type


def test_candidate_energy_and_carbon_remain_unavailable_not_zero() -> None:
	result = _base_result()
	result["optuna_trials"] = [
		{
			"trial_number": 3,
			"state": "PRUNED",
			"status": "pruned",
			"model_family": "lightgbm",
			"stage_history": [
				_stage(3, fidelity="low", score=0.5, energy=None, promotion="stopped")
			],
		}
	]
	result["pareto_analysis"] = summarize_pareto_analysis(
		analyze_pareto_candidates(result)
	)

	payload = build_comparison_payload(result)
	candidate = next(
		item for item in payload["candidates"] if item["source"] == "optuna"
	)

	assert candidate["energy_wh"] is None
	assert candidate["energy_status"] == "unavailable"
	assert candidate["carbon_gco2e"] is None
	assert candidate["carbon_status"] == "unavailable"
	assert candidate["pruned"] is True
	assert candidate["pareto_eligible"] is False
	assert payload["carbon_accounting"]["selected_candidate"] is None


def test_budget_constrained_flaml_result_has_no_pareto_point_or_candidate_energy() -> None:
	result = _base_result()
	result.update(
		{
			"final_model_source": "flaml",
			"final_selection_method": "flaml_budget_constrained",
			"pareto_unavailable_reason": (
				"No candidate-stage Pareto frontier was eligible."
			),
			"pareto_analysis": None,
			"pareto_selected_trial": None,
			"pareto_selected_fidelity": None,
			"optuna_trials": [],
			"final_refit_energy": {
				"energy_wh": 0.25,
				"energy_status": "measured",
				"energy_source": "windows_emi_v2",
				"energy_scope": "Intel RAPL package domain",
			},
			"final_refit_carbon": {
				"carbon_gco2e": 0.1,
				"carbon_unit": "gCO2e",
				"carbon_status": "calculated",
				"carbon_scope": "final_refit",
			},
			"carbon": {
				**_base_result()["carbon"],
				"final_refit": {
					"carbon_gco2e": 0.1,
					"carbon_unit": "gCO2e",
					"carbon_status": "calculated",
					"carbon_scope": "final_refit",
				},
			},
		}
	)

	comparison = build_comparison_payload(result)

	assert comparison["pareto"]["available"] is False
	assert comparison["pareto"]["reason"] == (
		"No candidate-stage Pareto frontier was eligible."
	)
	assert comparison["pareto"]["frontier_candidates"] == []
	assert comparison["carbon_accounting"]["final_refit"]["energy_wh"] == 0.25
	assert comparison["carbon_accounting"]["final_refit"]["carbon_gco2e"] == 0.1
	assert len(comparison["candidates"]) == 1
	assert comparison["candidates"][0]["source"] == "flaml"
	assert comparison["candidates"][0]["selected"] is True
	assert comparison["candidates"][0]["energy_wh"] is None
	assert comparison["candidates"][0]["carbon_gco2e"] is None


def test_comparison_contract_distinguishes_carbon_accounting_scopes() -> None:
	result = _base_result()
	result["pareto_selection_objective"] = (
		"maximize_validation_quality_minimize_candidate_stage_carbon"
	)
	result["pareto_carbon_intensity"] = {
		"value": 400.0,
		"unit": "gCO2e/kWh",
		"gco2e_per_kwh": 400.0,
		"source": "configured source",
		"region": "region-a",
	}
	result["pareto_selected_carbon"] = {
		"carbon_gco2e": 0.2,
		"carbon_unit": "gCO2e",
		"carbon_status": "calculated",
		"carbon_scope": "candidate_fidelity_stage",
	}
	result["carbon"]["flaml_aggregate_search"] = {
		"carbon_gco2e": 3.0,
		"carbon_unit": "gCO2e",
		"carbon_status": "calculated",
		"carbon_scope": "flaml_aggregate_search",
	}

	payload = build_comparison_payload(result)

	assert payload["summary"]["carbon_selection"]["objective"] == (
		"maximize_validation_quality_minimize_candidate_stage_carbon"
	)
	assert payload["summary"]["carbon_selection"]["emissions_scope"] == (
		"candidate_fidelity_stage"
	)
	assert payload["summary"]["carbon_selection"]["selected_carbon_gco2e"] == 0.2
	assert payload["summary"]["carbon_selection"]["intensity"]["source"] == (
		"configured source"
	)
	assert payload["carbon_accounting"]["selected_candidate"]["carbon_scope"] == (
		"candidate_fidelity_stage"
	)
	assert payload["carbon_accounting"]["run_level"]["carbon_scope"] == "run_level"
	assert payload["carbon_accounting"]["flaml_aggregate_search"]["carbon_scope"] == (
		"flaml_aggregate_search"
	)
	assert payload["carbon_accounting"]["final_refit"]["carbon_gco2e"] is None


def test_regression_payload_preserves_r2_and_descending_display_order() -> None:
	result = _base_result()
	result["optuna_trials"] = [
		{
			"trial_number": 10,
			"state": "COMPLETE",
			"status": "completed",
			"model_family": "lightgbm",
			"stage_history": [
				{
					**_stage(10, fidelity="high", score=-0.6, energy=None),
					"task_type": "regression",
					"quality_metric": "r2",
				}
			],
		},
		{
			"trial_number": 11,
			"state": "COMPLETE",
			"status": "completed",
			"model_family": "lightgbm",
			"stage_history": [
				{
					**_stage(11, fidelity="high", score=-1.0, energy=None),
					"task_type": "regression",
					"quality_metric": "r2",
				}
			],
		},
	]
	result.update(
		{
			"resolved_task_type": "regression",
			"task_type": "regression",
			"metric_used": "r2",
			"validation_metric": "r2",
			"validation_score": -0.5,
			"test_metric": "r2",
			"test_score": -0.8,
			"score": -0.8,
			"final_model_source": "flaml",
			"final_selection_method": "flaml",
			"pareto_selected_trial": None,
			"pareto_selected_fidelity": None,
			"pareto_analysis": None,
			"flaml_selection_score": -0.5,
		}
	)

	payload = build_comparison_payload(result)

	assert payload["summary"]["metric_name"] == "r2"
	assert payload["summary"]["test_score"] == -0.8
	assert [
		candidate["validation_score"]
		for candidate in payload["candidates"]
	] == [-0.5, -0.6, -1.0]
	assert [candidate["display_rank"] for candidate in payload["candidates"]] == [
		1,
		2,
		3,
	]
	assert payload["candidates"][0]["selected"] is True


def test_json_safe_contract_normalizes_non_finite_numpy_and_timestamps() -> None:
	value = json_safe_value(
		{
			"nan": np.float64(np.nan),
			"infinity": float("inf"),
			"count": np.int64(4),
			"when": np.datetime64("2026-10-30T00:00:00"),
		}
	)

	assert value == {
		"nan": None,
		"infinity": None,
		"count": 4,
		"when": "2026-10-30T00:00:00",
	}
	json.dumps(value, allow_nan=False)


def test_candidate_energy_is_unavailable_for_flaml_aggregate_measurement() -> None:
	result = _base_result()
	result["final_model_source"] = "flaml"
	result["flaml_selection_score"] = 0.9

	candidate = build_comparison_payload(result)["candidates"][0]

	assert candidate["source"] == "flaml"
	assert candidate["energy_wh"] is None
	assert candidate["energy_status"] == "unavailable"
	assert "aggregate" in candidate["carbon_unavailable_reason"]
