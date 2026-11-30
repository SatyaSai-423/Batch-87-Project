"""Research summaries and trade-off queries for standalone Pareto results."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any

from .pareto import (
	ParetoAnalysisResult,
	ParetoCandidate,
	ParetoProvenanceGroup,
)

_REPORT_SCHEMA_VERSION = "1.0"


def _json_safe(value: Any) -> Any:
	"""Convert report values to deterministic, strict-JSON-compatible values."""
	if value is None or isinstance(value, (str, bool, int)):
		return value
	if isinstance(value, float):
		if math.isfinite(value):
			return value
		return {"non_finite_float": str(value)}
	if isinstance(value, Mapping):
		return {
			str(key): _json_safe(item)
			for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
		}
	if isinstance(value, (tuple, list)):
		return [_json_safe(item) for item in value]
	return {"unserializable_type": type(value).__qualname__}


def _candidate_report(candidate: ParetoCandidate) -> dict[str, Any]:
	report = {
		"trial_number": candidate.trial_number,
		"model_family": candidate.model_family,
		"task_type": candidate.task_type,
		"fidelity": candidate.fidelity,
		"resource": _json_safe(candidate.resource),
		"validation_metric": candidate.validation_metric,
		"validation_score": candidate.validation_score,
		"data_split_id": candidate.data_split_id,
		"energy_wh": candidate.energy_wh,
		"energy_status": candidate.energy_status,
		"energy_source": candidate.energy_source,
		"energy_scope": candidate.energy_scope,
		"energy_method": candidate.energy_method,
		"measurement_boundary": candidate.measurement_boundary,
		"energy_measurement_type": candidate.energy_measurement_type,
		"trial_status": candidate.trial_status,
		"budget_status": candidate.budget_status,
		"trial_parameters": _json_safe(candidate.trial_parameters),
	}
	if candidate.carbon_status == "calculated":
		report.update(
			{
				"carbon_gco2e": candidate.carbon_gco2e,
				"carbon_unit": candidate.carbon_unit,
				"carbon_status": candidate.carbon_status,
				"carbon_scope": candidate.carbon_scope,
				"carbon_intensity_value": candidate.carbon_intensity_value,
				"carbon_intensity_unit": candidate.carbon_intensity_unit,
				"carbon_intensity_gco2e_per_kwh": (
					candidate.carbon_intensity_gco2e_per_kwh
				),
				"carbon_intensity_source": candidate.carbon_intensity_source,
				"carbon_intensity_region": candidate.carbon_intensity_region,
				"carbon_calculation_method": candidate.carbon_calculation_method,
			}
		)
	return report


def _provenance_report(group: ParetoProvenanceGroup) -> dict[str, Any]:
	report = {
		"task_type": group.task_type,
		"validation_metric": group.validation_metric,
		"data_split_id": group.data_split_id,
		"fidelity": group.fidelity,
		"measurement_boundary": group.measurement_boundary,
		"energy_measurement_type": group.energy_measurement_type,
		"energy_source": group.energy_source,
		"energy_scope": group.energy_scope,
		"energy_method": group.energy_method,
	}
	if group.carbon_intensity_value is not None:
		report.update(
			{
				"carbon_intensity_value": group.carbon_intensity_value,
				"carbon_intensity_unit": group.carbon_intensity_unit,
				"carbon_intensity_gco2e_per_kwh": (
					group.carbon_intensity_gco2e_per_kwh
				),
				"carbon_intensity_source": group.carbon_intensity_source,
				"carbon_intensity_region": group.carbon_intensity_region,
			}
		)
	return report


def _group_summary(group: ParetoProvenanceGroup) -> dict[str, Any]:
	best_score = max(
		(candidate.validation_score for candidate in group.candidates),
		default=None,
	)
	lowest_energy = min(
		(candidate.energy_wh for candidate in group.candidates),
		default=None,
	)
	lowest_carbon = min(
		(
			candidate.carbon_gco2e
			for candidate in group.candidates
			if candidate.carbon_gco2e is not None
		),
		default=None,
	)
	report = {
		"group_id": group.group_id,
		"provenance": _provenance_report(group),
		"eligible_count": len(group.candidates),
		"frontier_count": len(group.frontier_candidates),
		"dominated_count": len(group.dominated_candidates),
		"eligible_candidates": [
			_candidate_report(candidate)
			for candidate in group.candidates
		],
		"frontier_candidates": [
			_candidate_report(candidate)
			for candidate in group.frontier_candidates
		],
		"dominated_candidates": [
			_candidate_report(candidate)
			for candidate in group.dominated_candidates
		],
		"best_validation_quality": {
			"value": best_score,
			"candidates": [
				_candidate_report(candidate)
				for candidate in group.best_quality_candidates
			],
		},
		"lowest_energy": {
			"value_wh": lowest_energy,
			"candidates": [
				_candidate_report(candidate)
				for candidate in group.lowest_energy_candidates
			],
		},
	}
	if lowest_carbon is not None:
		report["lowest_carbon"] = {
			"value_gco2e": lowest_carbon,
			"candidates": [
				_candidate_report(candidate)
				for candidate in group.lowest_carbon_candidates
			],
		}
	return report


def summarize_pareto_analysis(
	analysis: ParetoAnalysisResult,
	*,
	production_model_selection_integration: bool = False,
) -> dict[str, Any]:
	"""Return a deterministic JSON-compatible report without recalculating Pareto."""
	exclusion_counts = Counter(
		excluded.reason for excluded in analysis.excluded_candidates
	)
	group_summaries = [
		_group_summary(group)
		for group in analysis.provenance_groups
	]
	report = {
		"schema_version": _REPORT_SCHEMA_VERSION,
		"report_type": (
			"quality_carbon_pareto"
			if analysis.selection_objective == "carbon"
			else "quality_energy_pareto_research"
		),
		"scope": (
			"candidate_stage_post_search_selection"
			if analysis.selection_objective == "carbon"
			else "research_only_candidate_level"
		),
		"production_model_selection_integration": (
			production_model_selection_integration
		),
		"methodology": {
			"primary_fidelity": analysis.primary_fidelity,
			"primary_resource_fraction": analysis.primary_resource_fraction,
			"quality_objective": "maximize_validation_quality",
			"energy_objective": "minimize_energy_wh",
			"training_budget_is_constraint": True,
			"held_out_test_used": False,
			"quality_tolerance": analysis.quality_tolerance,
			"energy_tolerance": analysis.energy_tolerance,
			"tolerances_require_predeclaration": True,
			"interpolation": False,
		},
		"candidate_accounting": {
			"records_considered": (
				analysis.eligible_count + analysis.excluded_count
			),
			"candidate_stage_records_considered": sum(
				analysis.fidelity_counts.values()
			),
			"eligible_candidate_count": analysis.eligible_count,
			"excluded_candidate_count": analysis.excluded_count,
			"exclusion_counts_by_reason": dict(sorted(exclusion_counts.items())),
			"provenance_strata_count": len(analysis.provenance_groups),
			"fidelity_counts": _json_safe(analysis.fidelity_counts),
		},
		"provenance_strata": group_summaries,
		"excluded_candidates": [
			{
				"reason": excluded.reason,
				"candidate": _json_safe(excluded.candidate),
			}
			for excluded in analysis.excluded_candidates
		],
	}
	if analysis.selection_objective == "carbon":
		report["report_type"] = "quality_carbon_pareto"
		report["scope"] = "candidate_stage_post_search_selection"
		methodology = report["methodology"]
		methodology.update(
			{
				"energy_objective": None,
				"carbon_objective": "minimize_candidate_stage_carbon_gco2e",
				"selection_objective": "carbon",
				"selection_objectives": [
					"maximize_validation_quality",
					"minimize_candidate_stage_carbon_gco2e",
				],
				"energy_is_reporting_only": True,
				"carbon_intensity": _json_safe(analysis.carbon_intensity),
				"carbon_energy_ordering_equivalence": (
					"With a common positive configured intensity, carbon and energy "
					"induce the same ordering and Pareto frontier."
				),
				"carbon_tolerance": analysis.carbon_tolerance,
			}
		)
	return report


def _validate_query_value(name: str, value: float, *, non_negative: bool) -> float:
	if (
		isinstance(value, bool)
		or not isinstance(value, Real)
		or not math.isfinite(float(value))
		or (non_negative and value < 0)
	):
		qualifier = "finite non-negative" if non_negative else "finite"
		raise ValueError(f"{name} must be a {qualifier} number.")
	return float(value)


def _no_match_result(threshold_name: str, threshold: float) -> dict[str, Any]:
	return {
		"group_id": None,
		"provenance": None,
		"status": "no_match",
		"reason": "no_eligible_candidates",
		"threshold": {threshold_name: threshold},
		"value": None,
		"candidates": [],
	}


def _query_by_group(
	analysis: ParetoAnalysisResult,
	*,
	query: str,
	threshold_name: str,
	threshold: float,
	select: Callable[
		[ParetoProvenanceGroup, float],
		tuple[tuple[ParetoCandidate, ...], float | None],
	],
) -> dict[str, Any]:
	results = []
	for group in analysis.provenance_groups:
		matches, value = select(group, threshold)
		results.append(
			{
				"group_id": group.group_id,
				"provenance": _provenance_report(group),
				"status": "available" if matches else "no_match",
				"reason": None if matches else "no_candidate_meets_threshold",
				"threshold": {threshold_name: threshold},
				"value": value,
				"candidates": [
					_candidate_report(candidate) for candidate in matches
				],
			}
		)
	if not results:
		results.append(_no_match_result(threshold_name, threshold))
	return {"query": query, "results": results}


def quality_at_energy_budget(
	analysis: ParetoAnalysisResult,
	energy_budget_wh: float,
) -> dict[str, Any]:
	"""Find best validation quality at or below an energy budget per stratum."""
	budget = _validate_query_value(
		"energy_budget_wh",
		energy_budget_wh,
		non_negative=True,
	)

	def select(
		group: ParetoProvenanceGroup,
		threshold: float,
	) -> tuple[tuple[ParetoCandidate, ...], float | None]:
		matches = tuple(
			candidate
			for candidate in group.candidates
			if candidate.energy_wh <= threshold
		)
		best_score = max(
			(candidate.validation_score for candidate in matches),
			default=None,
		)
		return (
			tuple(
				candidate
				for candidate in matches
				if candidate.validation_score == best_score
			),
			best_score,
		)

	return _query_by_group(
		analysis,
		query="quality_at_energy_budget",
		threshold_name="energy_budget_wh",
		threshold=budget,
		select=select,
	)


def energy_at_quality_target(
	analysis: ParetoAnalysisResult,
	quality_target: float,
) -> dict[str, Any]:
	"""Find minimum eligible energy meeting a quality target per stratum."""
	target = _validate_query_value(
		"quality_target",
		quality_target,
		non_negative=False,
	)

	def select(
		group: ParetoProvenanceGroup,
		threshold: float,
	) -> tuple[tuple[ParetoCandidate, ...], float | None]:
		matches = tuple(
			candidate
			for candidate in group.candidates
			if candidate.validation_score >= threshold
		)
		minimum_energy = min(
			(candidate.energy_wh for candidate in matches),
			default=None,
		)
		return (
			tuple(
				candidate
				for candidate in matches
				if candidate.energy_wh == minimum_energy
			),
			minimum_energy,
		)

	return _query_by_group(
		analysis,
		query="energy_at_quality_target",
		threshold_name="quality_target",
		threshold=target,
		select=select,
	)


def frontier_size_by_stratum(
	analysis: ParetoAnalysisResult,
) -> list[dict[str, Any]]:
	"""Return frontier counts separately for each provenance stratum."""
	return [
		{
			"group_id": group.group_id,
			"provenance": _provenance_report(group),
			"frontier_count": len(group.frontier_candidates),
		}
		for group in analysis.provenance_groups
	]


def best_quality_by_stratum(
	analysis: ParetoAnalysisResult,
) -> dict[str, Any]:
	"""Return all best-quality ties independently within every stratum."""
	return _extreme_candidates_by_stratum(
		analysis,
		query="best_validation_quality",
		candidates_attr="best_quality_candidates",
		value_attr="validation_score",
	)


def lowest_energy_by_stratum(
	analysis: ParetoAnalysisResult,
) -> dict[str, Any]:
	"""Return all lowest-energy ties independently within every stratum."""
	return _extreme_candidates_by_stratum(
		analysis,
		query="lowest_energy",
		candidates_attr="lowest_energy_candidates",
		value_attr="energy_wh",
	)


def _extreme_candidates_by_stratum(
	analysis: ParetoAnalysisResult,
	*,
	query: str,
	candidates_attr: str,
	value_attr: str,
) -> dict[str, Any]:
	results = []
	for group in analysis.provenance_groups:
		candidates: tuple[ParetoCandidate, ...] = getattr(
			group,
			candidates_attr,
		)
		results.append(
			{
				"group_id": group.group_id,
				"provenance": _provenance_report(group),
				"status": "available" if candidates else "no_match",
				"value": (
					getattr(candidates[0], value_attr)
					if candidates
					else None
				),
				"candidates": [
					_candidate_report(candidate) for candidate in candidates
				],
			}
		)
	if not results:
		results.append(
			{
				"group_id": None,
				"provenance": None,
				"status": "no_match",
				"reason": "no_eligible_candidates",
				"value": None,
				"candidates": [],
			}
		)
	return {"query": query, "results": results}


def compare_pareto_analyses(
	baseline: ParetoAnalysisResult,
	contribution: ParetoAnalysisResult,
	*,
	energy_budget_wh: float | None = None,
	quality_target: float | None = None,
) -> dict[str, Any]:
	"""Compare two existing analyses only within matching provenance strata."""
	methodology_fields = (
		"primary_fidelity",
		"primary_resource_fraction",
		"quality_tolerance",
		"energy_tolerance",
	)
	if any(
		getattr(baseline, field) != getattr(contribution, field)
		for field in methodology_fields
	):
		raise ValueError(
			"Baseline and contribution must use the same Pareto methodology."
		)
	if energy_budget_wh is not None:
		energy_budget_wh = _validate_query_value(
			"energy_budget_wh",
			energy_budget_wh,
			non_negative=True,
		)
	if quality_target is not None:
		quality_target = _validate_query_value(
			"quality_target",
			quality_target,
			non_negative=False,
		)

	baseline_groups = {
		group.group_id: group for group in baseline.provenance_groups
	}
	contribution_groups = {
		group.group_id: group for group in contribution.provenance_groups
	}
	group_ids = sorted(set(baseline_groups) | set(contribution_groups))
	provenance_comparisons = []
	for group_id in group_ids:
		baseline_group = baseline_groups.get(group_id)
		contribution_group = contribution_groups.get(group_id)
		representative_group = (
			baseline_group
			if baseline_group is not None
			else contribution_group
		)
		assert representative_group is not None
		provenance_comparisons.append(
			{
				"group_id": group_id,
				"status": (
					"matched"
					if baseline_group is not None and contribution_group is not None
					else "baseline_only"
					if contribution_group is None
					else "contribution_only"
				),
				"provenance": _provenance_report(representative_group),
				"baseline": (
					_group_summary(baseline_group)
					if baseline_group is not None
					else None
				),
				"contribution": (
					_group_summary(contribution_group)
					if contribution_group is not None
					else None
				),
			}
		)

	baseline_summary = summarize_pareto_analysis(baseline)
	contribution_summary = summarize_pareto_analysis(contribution)
	baseline_accounting = dict(baseline_summary["candidate_accounting"])
	contribution_accounting = dict(
		contribution_summary["candidate_accounting"]
	)
	baseline_accounting["frontier_count_sum_across_strata"] = sum(
		len(group.frontier_candidates) for group in baseline.provenance_groups
	)
	contribution_accounting["frontier_count_sum_across_strata"] = sum(
		len(group.frontier_candidates) for group in contribution.provenance_groups
	)
	report: dict[str, Any] = {
		"schema_version": _REPORT_SCHEMA_VERSION,
		"report_type": "baseline_contribution_quality_energy_comparison",
		"statistical_significance": "not_assessed",
		"methodology": baseline_summary["methodology"],
		"baseline": baseline_accounting,
		"contribution": contribution_accounting,
		"provenance_comparisons": provenance_comparisons,
	}
	if energy_budget_wh is not None:
		report["quality_at_energy_budget"] = {
			"energy_budget_wh": energy_budget_wh,
			"baseline": quality_at_energy_budget(
				baseline,
				energy_budget_wh,
			),
			"contribution": quality_at_energy_budget(
				contribution,
				energy_budget_wh,
			),
		}
	if quality_target is not None:
		report["energy_at_quality_target"] = {
			"quality_target": quality_target,
			"baseline": energy_at_quality_target(baseline, quality_target),
			"contribution": energy_at_quality_target(
				contribution,
				quality_target,
			),
		}
	return report
