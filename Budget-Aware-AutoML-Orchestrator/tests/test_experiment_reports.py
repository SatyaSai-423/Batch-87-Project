"""Tests for named text reports generated from persisted research artifacts."""

import json
from pathlib import Path

from scripts.generate_experiment_reports import generate_report, render_report


def _write_json(path: Path, value: dict) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(json.dumps(value), encoding="utf-8")


def _study_dir(tmp_path: Path) -> Path:
	study_dir = tmp_path / "manual_iris_seed42_60s_20261129T081009773Z"
	_write_json(
		study_dir / "experiment_manifest.json",
		{
			"study_id": study_dir.name,
			"created_at": "2026-11-29T08:10:16Z",
			"completed_at": "2026-11-29T08:11:45Z",
			"status": "completed",
			"conditions": [
				{
					"condition_id": "condition-000001",
					"mode": "baseline",
					"dataset_name": "iris",
					"seed": 42,
					"requested_training_budget_seconds": 60,
					"task_type": "classification",
				},
				{
					"condition_id": "condition-000002",
					"mode": "contribution",
					"dataset_name": "iris",
					"seed": 42,
					"requested_training_budget_seconds": 60,
					"task_type": "classification",
				},
			],
		},
	)
	return study_dir


def _condition_result(
	dataset_name: str,
	score: float,
	energy: float,
	carbon: float,
	*,
	mode: str,
) -> dict:
	return {
		"dataset_name": dataset_name,
		"resolved_task_type": "classification",
		"validation_score": score,
		"test_score": score,
		"validation_metric": "accuracy",
		"test_metric": "accuracy",
		"final_model_name": "extra_tree",
		"flaml_search_time": 12.25,
		"optuna_time": 3.5,
		"training_compute_time": 16.0,
		"final_training_time": 0.25,
		"total_elapsed_time": 17.0,
		"budget_exceeded": False,
		"budget_status": "within_budget",
		"resource_telemetry": {
			"energy_wh": energy,
			"energy_status": "calculated",
			"energy_source": "test-meter",
			"energy_scope": "whole workflow",
			"carbon_intensity_gco2e_per_kwh": 351.0,
			"carbon_intensity_unit": "gCO2e/kWh",
			"carbon_intensity_source": "test-factor",
			"carbon_intensity_region": "test-region",
		},
		"carbon": {
			"run_level": {
				"carbon_gco2e": carbon,
				"carbon_status": "calculated",
				"carbon_scope": "run_level",
				"carbon_intensity_gco2e_per_kwh": 351.0,
				"carbon_intensity_unit": "gCO2e/kWh",
				"carbon_intensity_source": "test-factor",
				"carbon_intensity_region": "test-region",
			}
		},
		"pareto_selected_energy_wh": 0.001,
		"final_refit_energy": 0.002,
		"condition_mode": mode,
	}


def test_report_uses_saved_whole_run_values_and_study_named_file(
	tmp_path: Path,
) -> None:
	study_dir = _study_dir(tmp_path)
	baseline = _condition_result("iris", 0.8, 1.25, 0.43875, mode="baseline")
	proposed = _condition_result("iris", 0.9, 0.75, 0.26325, mode="contribution")
	_write_json(
		study_dir / "conditions" / "condition-000001" / "result.json",
		{"result": baseline},
	)
	_write_json(
		study_dir / "conditions" / "condition-000002" / "result.json",
		{"result": proposed},
	)
	_write_json(
		study_dir / "attempts.json",
		{
			"attempts": [
				{
					"condition_id": "condition-000001",
					"mode": "baseline",
					"status": "Completed",
				},
				{
					"condition_id": "condition-000002",
					"mode": "contribution",
					"status": "Completed",
				},
			]
		},
	)

	report_path = generate_report(study_dir)
	report = report_path.read_text(encoding="utf-8")

	assert report_path.name == f"{study_dir.name}.txt"
	assert f"Experiment ID: {study_dir.name}" in report
	assert "Whole-Run Energy: 1.25 Wh [calculated]" in report
	assert "Whole-Run Energy: 0.75 Wh [calculated]" in report
	assert "Estimated Carbon Emissions: 0.43875 gCO2e [calculated]" in report
	assert "Estimated Carbon Emissions: 0.26325 gCO2e [calculated]" in report
	assert "Test Performance Difference: 0.09999999999999998 score units" in report
	assert (
		f"Carbon Emissions Difference: {0.26325 - 0.43875!r} gCO2e "
		"(Proposed - Baseline)"
	) in report
	assert "Candidate-stage Optuna energy/carbon" in report
	assert "0.001 Wh" not in report
	assert "final-refit energy are not used" in report
	assert not (tmp_path / "EXPERIMENT_RESULTS_INDEX.txt").exists()


def test_incomplete_failure_reason_and_unrecorded_metrics_are_not_fabricated(
	tmp_path: Path,
) -> None:
	study_dir = _study_dir(tmp_path)
	_write_json(
		study_dir / "attempts.json",
		{
			"attempts": [
				{
					"condition_id": "condition-000001",
					"mode": "baseline",
					"status": "failure",
					"failure": {
						"type": "RuntimeError",
						"reason": "final refit reserve was unavailable",
					},
				}
			]
		},
	)

	report = render_report(study_dir)

	assert "Experiment Status: Failed; reason: final refit reserve was unavailable" in report
	assert "Optuna Tuning Time: N/A (not applicable)" in report
	assert "Selected Model: N/A" in report
	assert "Test Score: N/A" in report
	assert "Elapsed Time Difference: N/A (one or both values were not recorded)" in report
	assert "Energy Difference: N/A (one or both values were not recorded)" in report
	assert "No attempt recorded" in report


def test_candidate_scoped_energy_is_not_reported_as_whole_run(
	tmp_path: Path,
) -> None:
	study_dir = _study_dir(tmp_path)
	_write_json(
		study_dir / "conditions" / "condition-000002" / "result.json",
		{
			"result": {
				"resource_telemetry": {
					"energy_wh": 0.012,
					"energy_status": "calculated",
					"energy_source": "candidate-meter",
					"energy_scope": "candidate-stage",
				},
				"carbon": {
					"run_level": {
						"carbon_scope": "run_level",
						"carbon_status": "unavailable",
						"carbon_gco2e": None,
					}
				},
			}
		},
	)

	report = render_report(study_dir)

	assert "Whole-Run Energy: N/A" in report
	assert "Estimated Carbon Emissions: N/A" in report
	assert "0.012 Wh" not in report


def test_over_budget_flag_is_disclosed_without_calling_it_within_budget(
	tmp_path: Path,
) -> None:
	study_dir = _study_dir(tmp_path)
	_write_json(
		study_dir / "conditions" / "condition-000001" / "result.json",
		{"result": {"budget_exceeded": True, "budget_status": "exceeded"}},
	)
	_write_json(
		study_dir / "attempts.json",
		{
			"attempts": [
				{
					"condition_id": "condition-000001",
					"mode": "baseline",
					"status": "Completed",
				}
			]
		},
	)

	report = render_report(study_dir)

	assert "Experiment Status: Completed (budget exceeded)" in report
	assert "Experiment Status: Completed (within configured budget)" not in report


def test_carbon_difference_requires_recorded_factor_provenance(
	tmp_path: Path,
) -> None:
	study_dir = _study_dir(tmp_path)
	for condition_id, mode, carbon in (
		("condition-000001", "baseline", 0.4),
		("condition-000002", "contribution", 0.3),
	):
		_write_json(
			study_dir / "conditions" / condition_id / "result.json",
			{
				"result": {
					"carbon": {
						"run_level": {
							"carbon_gco2e": carbon,
							"carbon_status": "calculated",
							"carbon_scope": "run_level",
							"carbon_intensity_gco2e_per_kwh": 351.0,
							"carbon_intensity_unit": "gCO2e/kWh",
						}
					}
				}
			},
		)
	_write_json(
		study_dir / "attempts.json",
		{
			"attempts": [
				{
					"condition_id": "condition-000001",
					"mode": "baseline",
					"status": "Completed",
				},
				{
					"condition_id": "condition-000002",
					"mode": "contribution",
					"status": "Completed",
				},
			]
		},
	)

	report = render_report(study_dir)

	assert "Carbon Emissions Difference: N/A (measurement metadata is not comparable)" in report
