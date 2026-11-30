"""Deterministic tests for standalone quality-versus-energy Pareto analysis."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from typing import Any

import pytest

from automl.carbon import CarbonIntensity, carbon_from_energy_record
import automl.optimizer.core as optimizer_core
import automl.trainer as trainer_module
from automl.optimizer import (
	ParetoSelectionError,
	analyze_pareto_candidates,
	select_pareto_candidate,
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
		"data_split_id": "sha256:fixed-validation-split",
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


def _trial(stage: dict[str, Any], **overrides: Any) -> dict[str, Any]:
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


def _excluded_reasons(result: Any) -> list[str]:
	return [excluded.reason for excluded in result.excluded_candidates]


def test_single_eligible_candidate_is_frontier() -> None:
	result = analyze_pareto_candidates([_trial(_stage())])

	assert result.eligible_count == 1
	assert result.excluded_count == 0
	assert len(result.provenance_groups) == 1
	assert result.frontier_candidates == result.eligible_candidates
	assert result.dominated_candidates == ()
	assert result.primary_fidelity == "high"
	assert result.primary_resource_fraction == 1.0
	candidate = result.frontier_candidates[0]
	assert candidate.trial_number == 1
	assert candidate.model_family == "lightgbm"
	assert candidate.validation_metric == "accuracy"
	assert candidate.energy_method == "validated package counter delta converted to Wh"


def test_final_selector_chooses_single_frontier_candidate() -> None:
	analysis = analyze_pareto_candidates(
		[_trial(_stage(trial_number=7, validation_score=0.91, energy_wh=0.8))]
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 7
	assert selected in analysis.frontier_candidates


def test_final_selector_prefers_best_validation_quality_on_frontier() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1, validation_score=0.8, energy_wh=0.5)),
			_trial(_stage(trial_number=2, validation_score=0.95, energy_wh=2.0)),
			_trial(_stage(trial_number=3, validation_score=0.9, energy_wh=1.0)),
		]
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 2
	assert selected in analysis.frontier_candidates


def test_final_selector_uses_lowest_energy_for_exact_quality_tie() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1, validation_score=0.9, energy_wh=2.0)),
			_trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.0)),
		]
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 2
	assert selected in analysis.frontier_candidates


def test_final_selector_uses_lowest_trial_for_exact_quality_and_energy_tie() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=9, validation_score=0.9, energy_wh=1.0)),
			_trial(_stage(trial_number=3, validation_score=0.9, energy_wh=1.0)),
		]
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 3
	assert selected in analysis.frontier_candidates


def test_final_selector_never_selects_dominated_candidate() -> None:
	dominated_high_quality = _trial(
		_stage(trial_number=1, validation_score=0.9, energy_wh=2.0)
	)
	dominator = _trial(
		_stage(trial_number=2, validation_score=0.95, energy_wh=1.0)
	)
	other_frontier = _trial(
		_stage(trial_number=3, validation_score=0.8, energy_wh=0.5)
	)
	analysis = analyze_pareto_candidates(
		[dominated_high_quality, dominator, other_frontier]
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 2
	assert selected not in analysis.dominated_candidates
	assert selected in analysis.frontier_candidates


def test_final_selector_fails_when_provenance_strata_are_incompatible() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1)),
			_trial(
				_stage(
					trial_number=2,
					energy_status="estimated",
					energy_source="calibrated_process_cpu",
					energy_scope="process-attributed CPU energy",
					energy_method="Calibration cal-1; CPU-time model",
					energy_measurement_type="estimated",
				)
			),
		]
	)

	with pytest.raises(ParetoSelectionError, match="incompatible_energy_provenance"):
		select_pareto_candidate(analysis)


def test_final_selector_fails_when_no_candidate_has_valid_energy() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(
				_stage(
					energy_status="unavailable",
					energy_wh=None,
				)
			)
		]
	)

	with pytest.raises(
		ParetoSelectionError,
		match="high_fidelity_candidates_have_unavailable_or_invalid_energy",
	):
		select_pareto_candidate(analysis)


def test_final_selector_fails_when_no_candidate_reaches_high_fidelity() -> None:
	stage = _stage(
		fidelity="low",
		resource={"parameter": "n_estimators", "allocated": 25, "maximum": 100},
		promotion_decision="stopped_below_low_median",
	)
	analysis = analyze_pareto_candidates(
		[_trial(stage, status="pruned", state="PRUNED")]
	)

	with pytest.raises(
		ParetoSelectionError,
		match="all_candidates_failed_pruned_or_budget_limited",
	):
		select_pareto_candidate(analysis)


def test_final_selector_accepts_zero_energy() -> None:
	analysis = analyze_pareto_candidates([_trial(_stage(energy_wh=0.0))])

	selected = select_pareto_candidate(analysis)

	assert selected.energy_wh == 0.0
	assert selected.trial_number == 1


def test_clear_domination_and_quality_energy_tradeoff() -> None:
	dominated = _trial(_stage(trial_number=1, validation_score=0.8, energy_wh=2.0))
	dominator = _trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.0))
	result = analyze_pareto_candidates([dominated, dominator])

	assert [item.trial_number for item in result.frontier_candidates] == [2]
	assert [item.trial_number for item in result.dominated_candidates] == [1]

	tradeoff = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1, validation_score=0.9, energy_wh=2.0)),
			_trial(_stage(trial_number=2, validation_score=0.8, energy_wh=1.0)),
		]
	)
	assert {item.trial_number for item in tradeoff.frontier_candidates} == {1, 2}
	assert tradeoff.dominated_candidates == ()


def test_identical_quality_and_energy_candidates_are_both_retained() -> None:
	result = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=2)),
			_trial(_stage(trial_number=1)),
		]
	)

	assert {item.trial_number for item in result.frontier_candidates} == {1, 2}
	assert result.dominated_candidates == ()


def test_zero_energy_is_valid() -> None:
	result = analyze_pareto_candidates(
		[_trial(_stage(energy_wh=0.0))]
	)

	assert result.eligible_count == 1
	assert result.frontier_candidates[0].energy_wh == 0.0


@pytest.mark.parametrize(
	("overrides", "reason"),
	[
		({"energy_status": "unavailable", "energy_wh": None}, "Energy status is unavailable."),
		({"energy_wh": None}, "Energy value is unavailable."),
		({"energy_wh": -0.01}, "Energy cannot be negative."),
		({"energy_wh": float("nan")}, "Energy must be a finite numeric value."),
		({"energy_wh": float("inf")}, "Energy must be a finite numeric value."),
	],
)
def test_unavailable_and_invalid_energy_is_excluded(
	overrides: dict[str, Any],
	reason: str,
) -> None:
	result = analyze_pareto_candidates([_trial(_stage(**overrides))])

	assert result.eligible_count == 0
	assert _excluded_reasons(result) == [reason]


@pytest.mark.parametrize(
	"field",
	[
		"energy_source",
		"energy_scope",
		"energy_method",
		"energy_measurement_type",
		"measurement_boundary",
		"data_split_id",
	],
)
def test_missing_provenance_is_excluded(field: str) -> None:
	result = analyze_pareto_candidates([_trial(_stage(**{field: None}))])

	assert result.eligible_count == 0
	assert result.excluded_count == 1
	assert f"Missing required candidate-energy field: {field}." in _excluded_reasons(
		result
	)


@pytest.mark.parametrize("fidelity", ["low", "medium"])
def test_low_and_medium_fidelity_are_excluded_from_primary_frontier(
	fidelity: str,
) -> None:
	stage = _stage(
		fidelity=fidelity,
		resource={"parameter": "n_estimators", "allocated": 25, "maximum": 100},
		promotion_decision=f"promoted_to_{'medium' if fidelity == 'low' else 'high'}",
	)
	result = analyze_pareto_candidates([_trial(stage)])

	assert result.eligible_count == 0
	assert _excluded_reasons(result) == [f"not_primary_fidelity:{fidelity}"]
	assert result.fidelity_counts == {fidelity: 1}


def test_completed_high_fidelity_candidate_is_eligible() -> None:
	result = analyze_pareto_candidates([_trial(_stage())])

	assert result.eligible_count == 1
	assert result.eligible_candidates[0].fidelity == "high"
	assert result.eligible_candidates[0].resource["allocated"] == 100


def test_high_label_with_partial_resource_is_excluded() -> None:
	result = analyze_pareto_candidates(
		[
			_trial(
				_stage(
					resource={
						"parameter": "n_estimators",
						"allocated": 99,
						"maximum": 100,
					}
				)
			)
		]
	)

	assert result.eligible_count == 0
	assert _excluded_reasons(result) == ["high_fidelity_resource_not_full"]


def test_measured_and_estimated_energy_are_separate_provenance_groups() -> None:
	estimated = _stage(
		trial_number=2,
		energy_status="estimated",
		energy_source="calibrated_process_cpu",
		energy_scope="process-attributed CPU energy",
		energy_method="Calibration cal-1 (cpu-seconds-v1); CPU-time model",
		energy_measurement_type="estimated",
	)
	result = analyze_pareto_candidates(
		[_trial(_stage()), _trial(estimated)]
	)

	assert result.eligible_count == 2
	assert len(result.provenance_groups) == 2
	assert {
		group.energy_measurement_type for group in result.provenance_groups
	} == {"measured", "estimated"}
	assert len(result.frontier_candidates) == 2


@pytest.mark.parametrize(
	"overrides",
	[
		{"energy_source": "another_source"},
		{"energy_scope": "another scope"},
		{"energy_method": "different package counter method"},
		{"measurement_boundary": "fit only"},
	],
)
def test_source_scope_or_boundary_mismatch_creates_separate_groups(
	overrides: dict[str, Any],
) -> None:
	result = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1)),
			_trial(_stage(trial_number=2, **overrides)),
		]
	)

	assert len(result.provenance_groups) == 2
	assert len(result.frontier_candidates) == 2


def test_task_split_and_metric_differences_are_not_compared() -> None:
	regression = _stage(
		trial_number=2,
		task_type="regression",
		quality_metric="r2",
		data_split_id="sha256:regression-split",
	)
	other_split = _stage(
		trial_number=3,
		data_split_id="sha256:another-classification-split",
	)
	result = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1)),
			_trial(regression),
			_trial(other_split),
		]
	)

	assert result.eligible_count == 3
	assert len(result.provenance_groups) == 3
	assert len(result.frontier_candidates) == 3


def test_metric_inconsistent_with_task_is_excluded() -> None:
	result = analyze_pareto_candidates(
		[_trial(_stage(quality_metric="f1"))]
	)

	assert result.eligible_count == 0
	assert _excluded_reasons(result) == ["validation_metric_mismatch:accuracy"]


@pytest.mark.parametrize("validation_score", [-0.01, 1.01])
def test_accuracy_outside_its_metric_range_is_excluded(
	validation_score: float,
) -> None:
	result = analyze_pareto_candidates(
		[_trial(_stage(validation_score=validation_score))]
	)

	assert result.eligible_count == 0
	assert _excluded_reasons(result) == ["validation_score_out_of_range"]


def test_flaml_aggregate_energy_is_explicitly_excluded() -> None:
	result = analyze_pareto_candidates(
		{
			"flaml_energy": {
				"energy_wh": 10.0,
				"measurement_level": "aggregate_search",
				"candidate_energy_comparison_eligible": False,
			},
			"optuna_trials": [],
		}
	)

	assert result.eligible_count == 0
	assert result.excluded_count == 1
	assert _excluded_reasons(result) == ["flaml_aggregate_not_candidate_level"]


def test_run_level_energy_is_not_used_as_a_pareto_candidate_objective() -> None:
	result = analyze_pareto_candidates(
		{
			"resource_telemetry": {
				"energy_wh": 999.0,
				"energy_status": "measured",
				"energy_source": "workflow_source",
			},
			"optuna_trials": [_trial(_stage(energy_wh=0.25))],
		}
	)

	assert result.eligible_count == 1
	assert result.eligible_candidates[0].energy_wh == 0.25


@pytest.mark.parametrize(
	("trial_overrides", "reason"),
	[
		({"status": "failed", "state": "FAIL"}, "trial_failed"),
		({"status": "pruned", "state": "PRUNED"}, "trial_pruned"),
		({"status": "budget_limited"}, "trial_budget_limited"),
		({"status": "completed", "stage_history": [_stage(promotion_decision=None)]},
		 "high_fidelity_stage_not_completed"),
	],
)
def test_failed_pruned_and_incomplete_candidates_are_excluded(
	trial_overrides: dict[str, Any],
	reason: str,
) -> None:
	result = analyze_pareto_candidates([_trial(_stage(), **trial_overrides)])

	assert result.eligible_count == 0
	assert reason in _excluded_reasons(result)


def test_out_of_budget_stage_is_excluded() -> None:
	result = analyze_pareto_candidates(
		[_trial(_stage(budget_status="fit_completed_after_deadline"))]
	)

	assert result.eligible_count == 0
	assert _excluded_reasons(result) == ["stage_not_completed_within_budget"]


def test_held_out_test_values_are_never_consulted() -> None:
	class TestScoreGuard(Mapping[str, Any]):
		def __init__(self, values: Mapping[str, Any]) -> None:
			self.values = dict(values)

		def __getitem__(self, key: str) -> Any:
			if key in {"test_score", "held_out_test_score"}:
				raise AssertionError("Pareto analysis must not read held-out test values.")
			return self.values[key]

		def __iter__(self) -> Iterator[str]:
			return iter(self.values)

		def __len__(self) -> int:
			return len(self.values)

	stage_values = _stage()
	stage_values["held_out_test_score"] = object()
	stage = TestScoreGuard(stage_values)

	result = analyze_pareto_candidates([_trial(stage)])

	assert result.eligible_count == 1


def _test_carbon_intensity(value: float = 400.0) -> CarbonIntensity:
	return CarbonIntensity(
		value=value,
		unit="gCO2e/kWh",
		source="test-grid-factor",
		region="test-region",
	)


def test_positive_factor_preserves_energy_frontier_and_selection() -> None:
	trials = [
		_trial(_stage(trial_number=1, validation_score=0.8, energy_wh=0.5)),
		_trial(_stage(trial_number=2, validation_score=0.95, energy_wh=2.0)),
		_trial(_stage(trial_number=3, validation_score=0.9, energy_wh=1.0)),
	]
	energy = analyze_pareto_candidates(trials)
	carbon = analyze_pareto_candidates(
		trials,
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)

	assert {
		candidate.trial_number for candidate in energy.frontier_candidates
	} == {
		candidate.trial_number for candidate in carbon.frontier_candidates
	}
	assert select_pareto_candidate(energy).trial_number == (
		select_pareto_candidate(carbon).trial_number
	)
	assert carbon.selection_objective == "carbon"
	assert carbon.carbon_intensity == {
		"value": 400.0,
		"unit": "gCO2e/kWh",
		"gco2e_per_kwh": 400.0,
		"source": "test-grid-factor",
		"region": "test-region",
	}


def _carbon_selection(stages: list[dict[str, Any]]) -> Any:
	return analyze_pareto_candidates(
		[_trial(stage) for stage in stages],
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)


def test_carbon_selection_prefers_lower_carbon_within_quality_tolerance() -> None:
	analysis = _carbon_selection(
		[
			_stage(trial_number=1, validation_score=0.93, energy_wh=0.010),
			_stage(trial_number=2, validation_score=0.92, energy_wh=0.004),
		]
	)

	assert {candidate.trial_number for candidate in analysis.frontier_candidates} == {
		1,
		2,
	}
	assert select_pareto_candidate(analysis).trial_number == 2


def test_carbon_selection_includes_quality_difference_at_tolerance_boundary() -> None:
	analysis = _carbon_selection(
		[
			_stage(trial_number=1, validation_score=0.93, energy_wh=0.010),
			_stage(trial_number=2, validation_score=0.91, energy_wh=0.004),
		]
	)

	assert select_pareto_candidate(analysis).trial_number == 2


def test_carbon_selection_keeps_higher_quality_outside_tolerance() -> None:
	analysis = _carbon_selection(
		[
			_stage(trial_number=1, validation_score=0.93, energy_wh=0.010),
			_stage(trial_number=2, validation_score=0.90, energy_wh=0.001),
		]
	)

	assert select_pareto_candidate(analysis).trial_number == 1


def test_carbon_selection_applies_same_tolerance_to_regression_r2() -> None:
	analysis = _carbon_selection(
		[
			_stage(
				trial_number=1,
				task_type="regression",
				quality_metric="r2",
				validation_score=0.93,
				energy_wh=0.010,
			),
			_stage(
				trial_number=2,
				task_type="regression",
				quality_metric="r2",
				validation_score=0.92,
				energy_wh=0.004,
			),
		]
	)

	assert select_pareto_candidate(analysis).trial_number == 2


@pytest.mark.parametrize(
	("lower_fidelity_score", "expected_trial"),
	[(0.92, 1), (0.99, 1)],
)
def test_carbon_selection_never_trades_across_fidelity_levels(
	lower_fidelity_score: float,
	expected_trial: int,
) -> None:
	analysis = _carbon_selection(
		[
			_stage(
				trial_number=1,
				fidelity="high",
				resource={"parameter": "n_estimators", "allocated": 75, "maximum": 75},
				validation_score=0.93,
				energy_wh=0.010,
			),
			_stage(
				trial_number=2,
				fidelity="low",
				resource={"parameter": "n_estimators", "allocated": 25, "maximum": 100},
				validation_score=lower_fidelity_score,
				energy_wh=0.001,
			),
		]
	)

	assert analysis.eligible_count == 1
	assert [candidate.trial_number for candidate in analysis.eligible_candidates] == [1]
	assert "not_primary_fidelity:low" in _excluded_reasons(analysis)
	assert select_pareto_candidate(analysis).trial_number == expected_trial


def test_carbon_selection_breaks_equal_carbon_by_quality_then_trial() -> None:
	equal_carbon = _carbon_selection(
		[
			_stage(trial_number=9, validation_score=0.93, energy_wh=0.010),
			_stage(trial_number=1, validation_score=0.92, energy_wh=0.010),
		]
	)
	equal_quality_and_carbon = _carbon_selection(
		[
			_stage(trial_number=9, validation_score=0.93, energy_wh=0.010),
			_stage(trial_number=3, validation_score=0.93, energy_wh=0.010),
		]
	)

	assert select_pareto_candidate(equal_carbon).trial_number == 9
	assert select_pareto_candidate(equal_quality_and_carbon).trial_number == 3


def test_selection_tolerance_does_not_change_exact_pareto_frontier() -> None:
	analysis = _carbon_selection(
		[
			_stage(trial_number=1, validation_score=0.93, energy_wh=0.010),
			_stage(trial_number=2, validation_score=0.91, energy_wh=0.004),
		]
	)
	frontier_before_selection = tuple(
		candidate.trial_number for candidate in analysis.frontier_candidates
	)

	assert analysis.quality_tolerance == 0.0
	assert set(frontier_before_selection) == {1, 2}
	assert select_pareto_candidate(analysis).trial_number == 2
	assert tuple(
		candidate.trial_number for candidate in analysis.frontier_candidates
	) == frontier_before_selection


def test_carbon_selection_ignores_held_out_test_scores() -> None:
	first = _carbon_selection(
		[
			_stage(
				trial_number=1,
				validation_score=0.93,
				energy_wh=0.010,
				test_score=0.0,
			),
			_stage(
				trial_number=2,
				validation_score=0.92,
				energy_wh=0.004,
				test_score=1.0,
			),
		]
	)
	reversed_test_scores = _carbon_selection(
		[
			_stage(
				trial_number=1,
				validation_score=0.93,
				energy_wh=0.010,
				test_score=1.0,
			),
			_stage(
				trial_number=2,
				validation_score=0.92,
				energy_wh=0.004,
				test_score=0.0,
			),
		]
	)

	assert select_pareto_candidate(first).trial_number == 2
	assert select_pareto_candidate(reversed_test_scores).trial_number == 2


def test_carbon_selection_uses_quality_then_carbon_then_trial_number() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=9, validation_score=0.9, energy_wh=1.0)),
			_trial(_stage(trial_number=3, validation_score=0.9, energy_wh=1.0)),
			_trial(_stage(trial_number=4, validation_score=0.9, energy_wh=2.0)),
			_trial(_stage(trial_number=1, validation_score=0.8, energy_wh=0.1)),
		],
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 3
	assert selected.carbon_gco2e == pytest.approx(0.4)
	assert selected in analysis.frontier_candidates
	assert selected not in analysis.dominated_candidates


def test_carbon_objective_reports_correct_dominance() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1, validation_score=0.8, energy_wh=2.0)),
			_trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.0)),
			_trial(_stage(trial_number=3, validation_score=0.7, energy_wh=0.5)),
		],
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)

	assert {candidate.trial_number for candidate in analysis.frontier_candidates} == {
		2,
		3,
	}
	assert [candidate.trial_number for candidate in analysis.dominated_candidates] == [1]


def test_carbon_selection_uses_candidate_stage_not_run_flaml_or_refit_carbon() -> None:
	result = {
		"resource_telemetry": {"energy_wh": 999.0, "carbon_gco2e": 0.0},
		"flaml_energy": {
			"energy_wh": 1000.0,
			"measurement_level": "aggregate_search",
			"candidate_energy_comparison_eligible": False,
			"carbon": {"carbon_gco2e": 0.0},
		},
		"final_refit": {"carbon_gco2e": 0.0},
		"optuna_trials": [
			_trial(_stage(trial_number=1, validation_score=0.8, energy_wh=0.5)),
			_trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.0)),
		],
	}
	analysis = analyze_pareto_candidates(
		result,
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)

	selected = select_pareto_candidate(analysis)

	assert selected.trial_number == 2
	assert selected.carbon_gco2e == pytest.approx(0.4)
	assert analysis.excluded_candidates[0].reason == (
		"flaml_aggregate_not_candidate_level"
	)


def test_carbon_selection_fails_closed_for_missing_or_zero_intensity() -> None:
	trials = [_trial(_stage())]

	with pytest.raises(ParetoSelectionError, match="carbon_intensity_required"):
		analyze_pareto_candidates(trials, selection_objective="carbon")

	with pytest.raises(ParetoSelectionError, match="carbon_intensity_required"):
		analyze_pareto_candidates(
			trials,
			selection_objective="carbon",
			carbon_intensity=_test_carbon_intensity(0.0),
		)


def test_negative_intensity_is_rejected_by_carbon_configuration() -> None:
	with pytest.raises(ValueError, match="finite and non-negative"):
		_test_carbon_intensity(-1.0)


@pytest.mark.parametrize(
	("carbon_overrides", "error"),
	[
		({"carbon_status": "unavailable", "carbon_gco2e": None},
		 "candidate_stage_carbon_unavailable"),
		({"carbon_gco2e": float("inf")}, "candidate_stage_carbon_invalid"),
		(
			{
				"carbon_intensity_value": 300.0,
				"carbon_intensity_gco2e_per_kwh": 300.0,
			},
			"incompatible_carbon_provenance",
		),
	],
)
def test_invalid_or_incompatible_recorded_carbon_fails_closed(
	carbon_overrides: dict[str, Any],
	error: str,
) -> None:
	stage = _stage()
	carbon = carbon_from_energy_record(
		stage,
		_test_carbon_intensity(),
		carbon_scope="candidate_fidelity_stage",
	).to_dict()
	carbon.update(carbon_overrides)
	stage["carbon"] = carbon

	with pytest.raises(ParetoSelectionError, match=error):
		analyze_pareto_candidates(
			[_trial(stage)],
			selection_objective="carbon",
			carbon_intensity=_test_carbon_intensity(),
		)


def test_carbon_selection_rejects_mixed_measured_and_estimated_provenance() -> None:
	analysis = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1)),
			_trial(
				_stage(
					trial_number=2,
					energy_status="estimated",
					energy_source="calibrated_process_cpu",
					energy_scope="process-attributed CPU energy",
					energy_method="Calibration cal-1; CPU-time model",
					energy_measurement_type="estimated",
				)
			),
		],
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)

	with pytest.raises(ParetoSelectionError, match="incompatible_energy_provenance"):
		select_pareto_candidate(analysis)


def test_regression_carbon_selection_uses_r2_and_ignores_test_score() -> None:
	stages = [
		_stage(
			trial_number=1,
			task_type="regression",
			quality_metric="r2",
			validation_score=0.7,
			energy_wh=0.5,
			test_score=1.0,
		),
		_stage(
			trial_number=2,
			task_type="regression",
			quality_metric="r2",
			validation_score=0.8,
			energy_wh=1.0,
			test_score=-100.0,
		),
	]
	analysis = analyze_pareto_candidates(
		[_trial(stage) for stage in stages],
		selection_objective="carbon",
		carbon_intensity=_test_carbon_intensity(),
	)

	assert {candidate.validation_metric for candidate in analysis.eligible_candidates} == {
		"r2"
	}
	assert select_pareto_candidate(analysis).trial_number == 2


def test_quality_tolerance_changes_only_quality_tie_comparison() -> None:
	first = _trial(_stage(trial_number=1, validation_score=0.9005, energy_wh=2.0))
	second = _trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.9995))

	exact = analyze_pareto_candidates([first, second])
	tolerant = analyze_pareto_candidates(
		[first, second],
		quality_tolerance=0.001,
	)

	assert {item.trial_number for item in exact.frontier_candidates} == {1, 2}
	assert [item.trial_number for item in tolerant.frontier_candidates] == [2]
	assert [item.trial_number for item in tolerant.dominated_candidates] == [1]


def test_energy_tolerance_changes_only_energy_tie_comparison() -> None:
	first = _trial(_stage(trial_number=1, validation_score=0.9, energy_wh=1.0005))
	second = _trial(_stage(trial_number=2, validation_score=0.8995, energy_wh=1.0))

	exact = analyze_pareto_candidates([first, second])
	tolerant = analyze_pareto_candidates(
		[first, second],
		energy_tolerance=0.001,
	)

	assert {item.trial_number for item in exact.frontier_candidates} == {1, 2}
	assert [item.trial_number for item in tolerant.frontier_candidates] == [1]
	assert [item.trial_number for item in tolerant.dominated_candidates] == [2]


def test_default_zero_tolerances_use_exact_objective_comparisons() -> None:
	result = analyze_pareto_candidates(
		[
			_trial(
				_stage(
					trial_number=1,
					validation_score=0.90000000001,
					energy_wh=0.99999999999,
				)
			),
			_trial(_stage(trial_number=2, validation_score=0.9, energy_wh=1.0)),
		]
	)

	assert result.quality_tolerance == 0.0
	assert result.energy_tolerance == 0.0
	assert [item.trial_number for item in result.frontier_candidates] == [1]


@pytest.mark.parametrize(
	("quality_tolerance", "energy_tolerance"),
	[(-1.0, 0.0), (0.0, -1.0), (float("nan"), 0.0), (0.0, float("inf"))],
)
def test_invalid_tolerances_are_rejected(
	quality_tolerance: float,
	energy_tolerance: float,
) -> None:
	with pytest.raises(ValueError):
		analyze_pareto_candidates(
			[],
			quality_tolerance=quality_tolerance,
			energy_tolerance=energy_tolerance,
		)


def test_provenance_groups_have_independent_frontiers_and_reporting_summaries() -> None:
	result = analyze_pareto_candidates(
		[
			_trial(_stage(trial_number=1, validation_score=0.9, energy_wh=2.0)),
			_trial(_stage(trial_number=2, validation_score=0.8, energy_wh=1.0)),
			_trial(
				_stage(
					trial_number=3,
					energy_source="second_energy_meter",
					validation_score=0.7,
					energy_wh=3.0,
				)
			),
		]
	)

	assert len(result.provenance_groups) == 2
	assert all(group.frontier_candidates for group in result.provenance_groups)
	assert len(result.best_quality_candidates) == 2
	assert len(result.lowest_energy_candidates) == 2


def test_analysis_is_deterministic_and_does_not_mutate_or_call_training_logic(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	records = [
		_trial(_stage(trial_number=2, validation_score=0.8, energy_wh=2.0)),
		_trial(_stage(trial_number=1, validation_score=0.9, energy_wh=1.0)),
	]
	original = deepcopy(records)

	def fail_if_called(*args: Any, **kwargs: Any) -> Any:
		raise AssertionError("Standalone analysis must not invoke training logic.")

	monkeypatch.setattr(optimizer_core, "should_promote", fail_if_called)
	monkeypatch.setattr(trainer_module, "fit_final_model", fail_if_called)

	first = analyze_pareto_candidates(records)
	second = analyze_pareto_candidates(list(reversed(records)))

	assert records == original
	assert [item.trial_number for item in first.frontier_candidates] == [
		item.trial_number for item in second.frontier_candidates
	]
	assert [group.group_id for group in first.provenance_groups] == [
		group.group_id for group in second.provenance_groups
	]


def test_empty_stage_history_is_reported_as_excluded() -> None:
	result = analyze_pareto_candidates(
		[{"trial_number": 1, "status": "completed", "stage_history": []}]
	)

	assert result.eligible_count == 0
	assert result.excluded_count == 1
	assert result.excluded_candidates[0].reason == "no_fidelity_stage_records"
