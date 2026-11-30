"""Deterministic tests for research reporting over Pareto analysis results."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Any

import pytest

from automl.carbon import CarbonIntensity
from automl.optimizer import (
	analyze_pareto_candidates,
	best_quality_by_stratum,
	compare_pareto_analyses,
	energy_at_quality_target,
	frontier_size_by_stratum,
	lowest_energy_by_stratum,
	quality_at_energy_budget,
	summarize_pareto_analysis,
)


def _stage(**overrides: Any) -> dict[str, Any]:
	record: dict[str, Any] = {
		"trial_number": 1,
		"model_family": "lightgbm",
		"task_type": "classification",
		"fidelity": "high",
		"resource": {
			"parameter": "n_estimators",
			"allocated": 100,
			"maximum": 100,
		},
		"validation_score": 0.9,
		"quality_metric": "accuracy",
		"data_split_id": "sha256:shared-validation-split",
		"energy_wh": 1.0,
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
	record.update(overrides)
	return record


def _trial(stage: Mapping[str, Any], **overrides: Any) -> dict[str, Any]:
	record: dict[str, Any] = {
		"trial_number": stage["trial_number"],
		"model_family": stage["model_family"],
		"status": "completed",
		"state": "COMPLETE",
		"params": {"n_estimators": 100},
		"stage_history": [stage],
	}
	record.update(overrides)
	return record


def _analysis(*stages: dict[str, Any]) -> Any:
	return analyze_pareto_candidates(
		[_trial(stage) for stage in stages]
	)


def _first_stratum(query_result: dict[str, Any]) -> dict[str, Any]:
	return query_result["results"][0]


def test_candidate_accounting_and_exclusion_counts() -> None:
	analysis = _analysis(
		_stage(trial_number=1),
		_stage(trial_number=2, energy_status="unavailable", energy_wh=None),
		_stage(
			trial_number=3,
			energy_wh=-1.0,
			energy_status="calculated",
		),
	)

	report = summarize_pareto_analysis(analysis)
	accounting = report["candidate_accounting"]

	assert accounting["records_considered"] == 3
	assert accounting["candidate_stage_records_considered"] == 3
	assert accounting["eligible_candidate_count"] == 1
	assert accounting["excluded_candidate_count"] == 2
	assert accounting["provenance_strata_count"] == 1
	assert accounting["exclusion_counts_by_reason"] == {
		"Energy cannot be negative.": 1,
		"Energy status is unavailable.": 1,
	}
	assert report["provenance_strata"][0]["eligible_count"] == 1
	assert report["production_model_selection_integration"] is False


def test_standalone_pareto_summary_does_not_claim_production_integration() -> None:
	report = summarize_pareto_analysis(_analysis(_stage()))

	assert report["production_model_selection_integration"] is False


def test_frontier_statistics_and_candidate_provenance_are_reported() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.8, energy_wh=2.0),
		_stage(trial_number=2, validation_score=0.9, energy_wh=1.0),
	)
	report = summarize_pareto_analysis(analysis)
	stratum = report["provenance_strata"][0]

	assert stratum["eligible_count"] == 2
	assert stratum["frontier_count"] == 1
	assert stratum["dominated_count"] == 1
	assert {item["trial_number"] for item in stratum["eligible_candidates"]} == {
		1,
		2,
	}
	assert [item["trial_number"] for item in stratum["dominated_candidates"]] == [1]
	assert stratum["frontier_candidates"][0]["trial_number"] == 2
	assert stratum["provenance"] == {
		"task_type": "classification",
		"validation_metric": "accuracy",
		"data_split_id": "sha256:shared-validation-split",
		"fidelity": "high",
		"measurement_boundary": "one fidelity stage",
		"energy_measurement_type": "measured",
		"energy_source": "windows_emi_v2",
		"energy_scope": "Intel RAPL package domain",
		"energy_method": "validated package counter delta converted to Wh",
	}
	assert stratum["best_validation_quality"]["value"] == 0.9
	assert stratum["lowest_energy"]["value_wh"] == 1.0
	assert report["methodology"]["held_out_test_used"] is False
	assert report["methodology"]["training_budget_is_constraint"] is True


def test_best_quality_and_lowest_energy_are_reported_per_stratum() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.95, energy_wh=2.0),
		_stage(trial_number=2, validation_score=0.8, energy_wh=0.5),
	)

	best = _first_stratum(best_quality_by_stratum(analysis))
	lowest = _first_stratum(lowest_energy_by_stratum(analysis))

	assert best["status"] == "available"
	assert best["value"] == 0.95
	assert [item["trial_number"] for item in best["candidates"]] == [1]
	assert lowest["status"] == "available"
	assert lowest["value"] == 0.5
	assert [item["trial_number"] for item in lowest["candidates"]] == [2]


def test_frontier_sizes_are_reported_separately() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.9, energy_wh=2.0),
		_stage(trial_number=2, validation_score=0.8, energy_wh=1.0),
	)

	sizes = frontier_size_by_stratum(analysis)

	assert len(sizes) == 1
	assert sizes[0]["frontier_count"] == 2
	assert sizes[0]["provenance"]["fidelity"] == "high"


def test_quality_at_energy_budget_returns_matching_candidate() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.9, energy_wh=1.0),
		_stage(trial_number=2, validation_score=0.95, energy_wh=3.0),
	)

	result = _first_stratum(quality_at_energy_budget(analysis, 1.5))

	assert result["status"] == "available"
	assert result["value"] == 0.9
	assert [item["trial_number"] for item in result["candidates"]] == [1]


def test_quality_at_energy_budget_returns_no_match_when_none_qualify() -> None:
	analysis = _analysis(_stage(energy_wh=2.0))

	result = _first_stratum(quality_at_energy_budget(analysis, 1.0))

	assert result["status"] == "no_match"
	assert result["reason"] == "no_candidate_meets_threshold"
	assert result["value"] is None
	assert result["candidates"] == []


def test_energy_at_quality_target_returns_matching_candidate() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.8, energy_wh=0.5),
		_stage(trial_number=2, validation_score=0.95, energy_wh=2.0),
		_stage(trial_number=3, validation_score=0.92, energy_wh=1.0),
	)

	result = _first_stratum(energy_at_quality_target(analysis, 0.9))

	assert result["status"] == "available"
	assert result["value"] == 1.0
	assert [item["trial_number"] for item in result["candidates"]] == [3]


def test_energy_at_quality_target_returns_no_match_when_none_qualify() -> None:
	analysis = _analysis(_stage(validation_score=0.8))

	result = _first_stratum(energy_at_quality_target(analysis, 0.9))

	assert result["status"] == "no_match"
	assert result["reason"] == "no_candidate_meets_threshold"
	assert result["value"] is None
	assert result["candidates"] == []


def test_tradeoff_queries_use_observed_candidates_without_interpolation() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.8, energy_wh=1.0),
		_stage(trial_number=2, validation_score=0.95, energy_wh=3.0),
	)

	quality_result = _first_stratum(
		quality_at_energy_budget(analysis, 2.0)
	)
	energy_result = _first_stratum(
		energy_at_quality_target(analysis, 0.9)
	)

	assert quality_result["value"] == 0.8
	assert quality_result["candidates"][0]["trial_number"] == 1
	assert energy_result["value"] == 3.0
	assert energy_result["candidates"][0]["trial_number"] == 2


def test_provenance_strata_remain_separate_in_summary_and_queries() -> None:
	estimated = _stage(
		trial_number=2,
		energy_status="estimated",
		energy_source="calibrated_process_cpu",
		energy_scope="process-attributed CPU energy",
		energy_method="cpu-time calibration",
		energy_measurement_type="estimated",
	)
	other_split = _stage(
		trial_number=3,
		data_split_id="sha256:second-split",
	)
	analysis = _analysis(_stage(trial_number=1), estimated, other_split)

	report = summarize_pareto_analysis(analysis)
	queries = quality_at_energy_budget(analysis, 2.0)["results"]

	assert report["candidate_accounting"]["provenance_strata_count"] == 3
	assert len(queries) == 3
	assert {
		item["provenance"]["energy_measurement_type"] for item in queries
	} == {"measured", "estimated"}
	assert len(
		{
			item["provenance"]["data_split_id"]
			for item in queries
		}
	) == 2


@pytest.mark.parametrize(
	"overrides",
	[
		{
			"task_type": "regression",
			"quality_metric": "r2",
			"validation_score": 0.7,
		},
		{
			"quality_metric": "accuracy",
			"data_split_id": "sha256:another-split",
		},
		{
			"energy_scope": "another package scope",
		},
		{
			"measurement_boundary": "fit-only",
		},
		{
			"energy_method": "a different package counter method",
		},
	],
)
def test_task_split_metric_or_energy_provenance_are_not_combined(
	overrides: dict[str, Any],
) -> None:
	analysis = _analysis(
		_stage(trial_number=1),
		_stage(trial_number=2, **overrides),
	)

	assert len(analysis.provenance_groups) == 2
	assert len(frontier_size_by_stratum(analysis)) == 2


def test_summary_and_queries_are_deterministic_and_strict_json() -> None:
	analysis = _analysis(
		_stage(trial_number=2, validation_score=0.8, energy_wh=2.0),
		_stage(trial_number=1, validation_score=0.9, energy_wh=1.0),
	)
	first = summarize_pareto_analysis(analysis)
	second = summarize_pareto_analysis(
		analyze_pareto_candidates(
			[
				_trial(_stage(trial_number=1, validation_score=0.9, energy_wh=1.0)),
				_trial(_stage(trial_number=2, validation_score=0.8, energy_wh=2.0)),
			]
		)
	)

	assert first == second
	json.dumps(first, sort_keys=True, allow_nan=False)


def test_empty_analysis_returns_empty_summary_and_explicit_query_no_match() -> None:
	analysis = analyze_pareto_candidates([])
	report = summarize_pareto_analysis(analysis)

	assert report["candidate_accounting"]["records_considered"] == 0
	assert report["candidate_accounting"]["eligible_candidate_count"] == 0
	assert report["candidate_accounting"]["excluded_candidate_count"] == 0
	assert report["provenance_strata"] == []
	assert _first_stratum(quality_at_energy_budget(analysis, 1.0)) == {
		"group_id": None,
		"provenance": None,
		"status": "no_match",
		"reason": "no_eligible_candidates",
		"threshold": {"energy_budget_wh": 1.0},
		"value": None,
		"candidates": [],
	}
	assert frontier_size_by_stratum(analysis) == []


def test_baseline_contribution_comparison_uses_synthetic_compatible_data() -> None:
	baseline = _analysis(
		_stage(trial_number=1, validation_score=0.8, energy_wh=2.0),
		_stage(trial_number=2, energy_status="unavailable", energy_wh=None),
	)
	contribution = _analysis(
		_stage(trial_number=3, validation_score=0.9, energy_wh=1.5),
	)

	report = compare_pareto_analyses(
		baseline,
		contribution,
		energy_budget_wh=2.0,
		quality_target=0.85,
	)

	assert report["statistical_significance"] == "not_assessed"
	assert report["baseline"]["eligible_candidate_count"] == 1
	assert report["baseline"]["excluded_candidate_count"] == 1
	assert report["baseline"]["frontier_count_sum_across_strata"] == 1
	assert report["baseline"]["exclusion_counts_by_reason"] == {
		"Energy status is unavailable.": 1
	}
	assert report["contribution"]["eligible_candidate_count"] == 1
	assert report["contribution"]["frontier_count_sum_across_strata"] == 1
	assert report["provenance_comparisons"][0]["status"] == "matched"
	assert report["provenance_comparisons"][0]["baseline"]["best_validation_quality"][
		"value"
	] == 0.8
	assert report["provenance_comparisons"][0]["contribution"][
		"best_validation_quality"
	]["value"] == 0.9
	assert report["quality_at_energy_budget"]["energy_budget_wh"] == 2.0
	assert report["energy_at_quality_target"]["quality_target"] == 0.85
	json.dumps(report, sort_keys=True, allow_nan=False)


def test_comparison_rejects_different_tolerances() -> None:
	baseline = analyze_pareto_candidates([])
	contribution = analyze_pareto_candidates([], quality_tolerance=0.01)

	with pytest.raises(ValueError, match="same Pareto methodology"):
		compare_pareto_analyses(baseline, contribution)


def test_reporting_does_not_read_held_out_test_values() -> None:
	class TestScoreGuard(Mapping[str, Any]):
		def __init__(self, values: Mapping[str, Any]) -> None:
			self.values = dict(values)

		def __getitem__(self, key: str) -> Any:
			if key in {"test_score", "held_out_test_score"}:
				raise AssertionError("Research reporting must not read test values.")
			return self.values[key]

		def __iter__(self) -> Iterator[str]:
			return iter(self.values)

		def __len__(self) -> int:
			return len(self.values)

	stage = TestScoreGuard(
		_stage(
			held_out_test_score=object(),
			test_score=object(),
		)
	)
	analysis = analyze_pareto_candidates(
		[_trial(stage)]
	)
	report = summarize_pareto_analysis(analysis)

	assert report["candidate_accounting"]["eligible_candidate_count"] == 1
	assert "held_out_test_score" not in json.dumps(report)


def test_reporting_leaves_existing_pareto_analysis_result_unchanged() -> None:
	analysis = _analysis(
		_stage(trial_number=1, validation_score=0.8, energy_wh=2.0),
		_stage(trial_number=2, validation_score=0.9, energy_wh=1.0),
	)
	before = deepcopy(analysis)

	summarize_pareto_analysis(analysis)
	quality_at_energy_budget(analysis, 1.5)
	energy_at_quality_target(analysis, 0.85)
	compare_pareto_analyses(analysis, analysis)

	assert analysis == before
	assert [item.trial_number for item in analysis.frontier_candidates] == [2]


def test_carbon_selection_report_exposes_objective_scope_and_intensity() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1, validation_score=0.8, energy_wh=2.0)),
			_trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.0)),
		],
		selection_objective="carbon",
		carbon_intensity=CarbonIntensity(
			value=400.0,
			unit="gCO2e/kWh",
			source="configured-grid-factor",
			region="region-a",
		),
	)

	report = summarize_pareto_analysis(
		analysis,
		production_model_selection_integration=True,
	)
	methodology = report["methodology"]
	candidate = report["provenance_strata"][0]["frontier_candidates"][0]

	assert report["report_type"] == "quality_carbon_pareto"
	assert report["scope"] == "candidate_stage_post_search_selection"
	assert report["production_model_selection_integration"] is True
	assert methodology["quality_objective"] == "maximize_validation_quality"
	assert methodology["carbon_objective"] == (
		"minimize_candidate_stage_carbon_gco2e"
	)
	assert methodology["energy_objective"] is None
	assert methodology["energy_is_reporting_only"] is True
	assert methodology["carbon_intensity"]["source"] == "configured-grid-factor"
	assert candidate["carbon_gco2e"] == pytest.approx(0.4)
	assert candidate["carbon_scope"] == "candidate_fidelity_stage"
	assert candidate["energy_wh"] == 1.0
	assert candidate["carbon_intensity_region"] == "region-a"


@pytest.mark.parametrize(
	("function", "value"),
	[
		(quality_at_energy_budget, -1.0),
		(quality_at_energy_budget, float("nan")),
		(energy_at_quality_target, float("inf")),
	],
)
def test_invalid_tradeoff_thresholds_are_rejected(
	function: Any,
	value: float,
) -> None:
	analysis = _analysis(_stage())

	with pytest.raises(ValueError):
		function(analysis, value)
