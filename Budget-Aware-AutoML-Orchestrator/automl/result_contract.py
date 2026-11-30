"""Canonical, JSON-safe result contract for model comparison."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from datetime import date, datetime
from numbers import Real
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CandidateResult:
	"""One observed FLAML selection or Optuna fidelity-stage candidate."""

	candidate_id: str
	trial_id: int | str | None
	model_family: str | None
	estimator_name: str | None
	source: str
	fidelity: str | None
	resource_allocation: Mapping[str, Any] | None
	status: str | None
	validation_score: float | None
	metric_name: str | None
	duration_seconds: float | None
	energy_wh: float | None
	energy_unit: str
	energy_status: str
	energy_source: str | None
	energy_scope: str | None
	energy_method: str | None
	carbon_gco2e: float | None
	carbon_unit: str
	carbon_status: str
	carbon_intensity_value: float | None
	carbon_intensity_unit: str | None
	carbon_intensity_gco2e_per_kwh: float | None
	carbon_intensity_source: str | None
	carbon_intensity_region: str | None
	carbon_scope: str | None
	carbon_calculation_method: str | None
	carbon_underlying_energy_status: str
	carbon_underlying_energy_source: str | None
	carbon_unavailable_reason: str | None
	promotion_status: str | None
	pruned: bool | None
	promoted: bool | None
	pareto_eligible: bool | None
	pareto_frontier: bool | None
	pareto_exclusion_reason: str | None
	selected: bool
	failure_reason: str | None
	display_rank: int = 0


def json_safe_value(value: Any) -> Any:
	"""Convert supported runtime values to strict-JSON values, nulling non-finite numbers."""
	if value is None or isinstance(value, (str, bool, int)):
		return value
	if isinstance(value, np.generic):
		return json_safe_value(value.item())
	if isinstance(value, Real):
		number = float(value)
		return number if math.isfinite(number) else None
	if isinstance(value, (datetime, date)):
		return value.isoformat()
	if isinstance(value, Path):
		return str(value)
	if is_dataclass(value) and not isinstance(value, type):
		return json_safe_value(asdict(value))
	if isinstance(value, Mapping):
		return {
			str(key): json_safe_value(item)
			for key, item in value.items()
		}
	if isinstance(value, np.ndarray):
		return json_safe_value(value.tolist())
	if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
		return [json_safe_value(item) for item in value]
	if hasattr(value, "isoformat") and callable(value.isoformat):
		return value.isoformat()
	raise TypeError(
		f"Unsupported value for JSON response: {type(value).__qualname__}"
	)


def build_comparison_payload(result: Mapping[str, Any]) -> dict[str, Any]:
	"""Build dashboard-ready summary, candidates, resources, and existing Pareto data."""
	task_type = result.get("resolved_task_type", result.get("task_type"))
	metric_name = result.get("metric_used")
	candidates = _candidate_results(result, str(metric_name) if metric_name else None)
	candidates.sort(
		key=lambda item: (
			item.validation_score is None,
			-(item.validation_score or 0.0),
			item.candidate_id,
		)
	)
	ranked_candidates = [
		{**asdict(candidate), "display_rank": index}
		for index, candidate in enumerate(candidates, start=1)
	]
	requested_budget = _optional_number(result.get("time_budget"))
	budget_used = _optional_number(
		result.get("training_compute_time", result.get("training_time"))
	)
	run_carbon = _mapping(result.get("carbon")).get("run_level", {})
	if not isinstance(run_carbon, Mapping):
		run_carbon = {}
	telemetry = _telemetry_mapping(result.get("resource_telemetry"))
	energy_wh = _optional_number(telemetry.get("energy_wh"))
	energy_status = (
		str(telemetry.get("energy_status") or "unavailable")
		if energy_wh is not None
		else "unavailable"
	)
	energy_measurement_type = (
		"estimated"
		if energy_status == "estimated"
		else "measured"
		if energy_status in {"measured", "calculated"}
		else "unavailable"
	)
	pareto_report = result.get("pareto_analysis")
	pareto = _pareto_payload(result, pareto_report)
	pareto_methodology = _mapping(_mapping(pareto_report).get("methodology"))
	carbon_results = _mapping(result.get("carbon"))
	selected_carbon = _mapping(result.get("pareto_selected_carbon"))
	final_refit_carbon = _mapping(
		carbon_results.get("final_refit", result.get("final_refit_carbon"))
	)
	final_refit_energy = _mapping(result.get("final_refit_energy"))
	selection_intensity = (
		_mapping(pareto_methodology.get("carbon_intensity"))
		or _mapping(result.get("pareto_carbon_intensity"))
	)
	selected_model = {
		"name": result.get("final_model_name", result.get("best_model_name")),
		"family": result.get("final_model_family"),
		"source": result.get("final_model_source"),
		"parameters": result.get("final_model_params"),
	}
	summary = {
		"run_id": result.get("run_id", result.get("experiment_id")),
		"mlflow_run_id": _mapping(result.get("mlflow_tracking")).get("run_id"),
		"dataset": result.get("dataset_name"),
		"dataset_hash": result.get("dataset_hash"),
		"target": result.get("target_column"),
		"requested_task_type": result.get("requested_task_type"),
		"resolved_task_type": task_type,
		"metric_name": metric_name,
		"validation_score": _optional_number(result.get("validation_score")),
		"final_refit_validation_score": _optional_number(
			result.get("final_refit_validation_score")
		),
		"pareto_selected_validation_score": _optional_number(
			result.get("pareto_selected_validation_score")
		),
		"test_score": _optional_number(
			result.get("test_score", result.get("score"))
		),
		"selected_model": selected_model,
		"selected_trial": result.get("pareto_selected_trial"),
		"selected_fidelity": result.get("pareto_selected_fidelity"),
		"selection_method": result.get("final_selection_method"),
		"selection_objectives": result.get("final_selection_objectives"),
		"selection_reason": result.get("selection_reason"),
		"selection_status": result.get("optuna_status"),
		"selected_candidate_carbon_gco2e": _optional_number(
			selected_carbon.get("carbon_gco2e")
		),
		"selected_candidate_carbon_scope": selected_carbon.get("carbon_scope"),
		"carbon_selection": {
			"objective": result.get("pareto_selection_objective"),
			"emissions_scope": (
				"candidate_fidelity_stage"
				if result.get("pareto_selection_objective")
				else None
			),
			"carbon_unit": selected_carbon.get("carbon_unit", "gCO2e"),
			"selected_carbon_gco2e": _optional_number(
				selected_carbon.get("carbon_gco2e")
			),
			"intensity": selection_intensity or None,
		},
		"split": {
			"data_split_id": result.get("data_split_id"),
			"random_seed": result.get("random_seed"),
			"train_samples": result.get("train_samples"),
			"validation_samples": result.get("validation_samples"),
			"test_samples": result.get("test_samples"),
		},
		"budget_requested": requested_budget,
		"budget_used": budget_used,
		"budget_remaining": (
			max(0.0, requested_budget - budget_used)
			if requested_budget is not None and budget_used is not None
			else None
		),
		"budget_status": result.get("budget_status"),
		"budget_exceeded": result.get("budget_exceeded"),
		"search_time": _optional_number(result.get("search_time")),
		"training_time": _optional_number(
			result.get("training_compute_time", result.get("training_time"))
		),
		"final_refit_reserve": _optional_number(
			result.get("final_training_reserve_seconds")
		),
		"final_refit_time": _optional_number(result.get("final_training_time")),
		"end_to_end_time": _optional_number(
			result.get("end_to_end_elapsed_time")
		),
		"training_budget_definition": result.get("training_budget_definition"),
	}
	resource_summary = {
		"energy_wh": energy_wh,
		"energy_unit": "Wh",
		"energy_status": energy_status,
		"energy_measurement_type": energy_measurement_type,
		"energy_source": telemetry.get("energy_source") or "none",
		"energy_unavailable_source": telemetry.get("energy_unavailable_source"),
		"energy_unavailable_reason": telemetry.get("energy_unavailable_reason"),
		"energy_fallback_source": telemetry.get("energy_fallback_source"),
		"energy_scope": telemetry.get("energy_scope") or "unavailable",
		"energy_method": telemetry.get("energy_method") or "unavailable",
		"carbon_gco2e": _optional_number(run_carbon.get("carbon_gco2e")),
		"carbon_unit": run_carbon.get("carbon_unit", "gCO2e"),
		"carbon_status": run_carbon.get("carbon_status") or "unavailable",
		"carbon_intensity_value": _optional_number(
			run_carbon.get("carbon_intensity_value")
		),
		"carbon_intensity_unit": run_carbon.get("carbon_intensity_unit"),
		"carbon_intensity_gco2e_per_kwh": _optional_number(
			run_carbon.get("carbon_intensity_gco2e_per_kwh")
		),
		"carbon_intensity_source": run_carbon.get("carbon_intensity_source"),
		"carbon_intensity_region": run_carbon.get("carbon_intensity_region"),
		"carbon_scope": run_carbon.get("carbon_scope"),
		"carbon_calculation_method": run_carbon.get("calculation_method"),
		"carbon_underlying_energy_status": run_carbon.get(
			"energy_status", "unavailable"
		),
		"carbon_underlying_energy_source": run_carbon.get("energy_source", "none"),
		"carbon_underlying_energy_scope": run_carbon.get("energy_scope"),
		"carbon_underlying_energy_method": run_carbon.get("energy_method"),
		"carbon_unavailable_reason": run_carbon.get("unavailable_reason"),
		"cpu_usage_percent": _optional_number(result.get("cpu_usage")),
		"cpu_utilization_percent": _optional_number(
			telemetry.get("cpu_utilization_percent")
		),
		"ram_usage_percent": _optional_number(result.get("ram_usage")),
		"peak_memory_mb": _optional_number(telemetry.get("peak_memory_mb")),
		"training_time_seconds": summary["training_time"],
		"end_to_end_time_seconds": summary["end_to_end_time"],
	}
	return json_safe_value(
		{
			"schema_version": "1.0",
			"summary": summary,
			"resources": resource_summary,
			"candidates": ranked_candidates,
			"candidate_ordering": (
				"Display-only validation-score descending; ties by candidate ID. "
				"This order does not affect selection."
			),
			"carbon_accounting": {
				"selection_scope": "candidate_fidelity_stage"
				if result.get("pareto_selection_objective")
				else None,
				"selected_candidate": selected_carbon or None,
				"run_level": _mapping(carbon_results.get("run_level")) or None,
				"flaml_aggregate_search": (
					_mapping(carbon_results.get("flaml_aggregate_search")) or None
				),
				"final_refit": {
					"status": final_refit_carbon.get(
						"carbon_status",
						final_refit_energy.get(
							"energy_status",
							"not_separately_measured",
						),
					),
					"reason": final_refit_carbon.get(
						"unavailable_reason",
						(
							"Final-refit energy was not separately measured."
							if final_refit_energy.get("energy_status")
							== "unavailable"
							else None
						),
					),
					"energy_wh": _optional_number(
						final_refit_energy.get("energy_wh")
					),
					"energy_status": final_refit_energy.get(
						"energy_status", "unavailable"
					),
					"energy_source": final_refit_energy.get("energy_source"),
					"energy_unavailable_source": final_refit_energy.get(
						"energy_unavailable_source"
					),
					"energy_unavailable_reason": final_refit_energy.get(
						"energy_unavailable_reason"
					),
					"energy_fallback_source": final_refit_energy.get(
						"energy_fallback_source"
					),
					"energy_scope": final_refit_energy.get("energy_scope"),
					"carbon_gco2e": _optional_number(
						final_refit_carbon.get("carbon_gco2e")
					),
					"carbon_unit": final_refit_carbon.get(
						"carbon_unit", "gCO2e"
					),
					"carbon_status": final_refit_carbon.get(
						"carbon_status", "unavailable"
					),
					"carbon_scope": final_refit_carbon.get("carbon_scope"),
					"carbon_intensity_value": _optional_number(
						final_refit_carbon.get("carbon_intensity_value")
					),
					"carbon_intensity_unit": final_refit_carbon.get(
						"carbon_intensity_unit"
					),
					"carbon_intensity_source": final_refit_carbon.get(
						"carbon_intensity_source"
					),
				},
			},
			"pareto": pareto,
		}
	)


def _candidate_results(
	result: Mapping[str, Any],
	metric_name: str | None,
) -> list[CandidateResult]:
	analysis = _mapping(result.get("pareto_analysis"))
	analysis_available = bool(analysis)
	eligible = _pareto_ids(analysis, "eligible_candidates")
	frontier = _pareto_ids(analysis, "frontier_candidates")
	exclusions = _pareto_exclusions(analysis)
	selected_trial = result.get("pareto_selected_trial")
	selected_fidelity = result.get("pareto_selected_fidelity")
	selected_source = result.get("final_model_source")
	candidates: list[CandidateResult] = []
	flaml_score = _optional_number(result.get("flaml_selection_score"))
	if flaml_score is not None:
		is_selected = selected_source != "optuna"
		candidates.append(
			CandidateResult(
				candidate_id="flaml:selected",
				trial_id=None,
				model_family=_optional_string(result.get("final_model_family")),
				estimator_name=_optional_string(
					result.get("best_model_name", result.get("final_model_name"))
				),
				source="flaml",
				fidelity=None,
				resource_allocation=None,
				status="selected_by_flaml",
				validation_score=flaml_score,
				metric_name=metric_name,
				duration_seconds=_optional_number(result.get("search_time")),
				energy_wh=None,
				energy_unit="Wh",
				energy_status="unavailable",
				energy_source=None,
				energy_scope=None,
				energy_method=None,
				carbon_gco2e=None,
				carbon_unit="gCO2e",
				carbon_status="unavailable",
				carbon_intensity_value=None,
				carbon_intensity_unit=None,
				carbon_intensity_gco2e_per_kwh=None,
				carbon_intensity_source=None,
				carbon_intensity_region=None,
				carbon_scope=None,
				carbon_calculation_method=None,
				carbon_underlying_energy_status="unavailable",
				carbon_underlying_energy_source=None,
				carbon_unavailable_reason=(
					"FLAML energy is an aggregate search measurement, not "
					"candidate-level energy."
				),
				promotion_status=None,
				pruned=None,
				promoted=None,
				pareto_eligible=None,
				pareto_frontier=None,
				pareto_exclusion_reason=None,
				selected=is_selected,
				failure_reason=None,
			)
		)

	trials = result.get("optuna_trials")
	if not isinstance(trials, Sequence) or isinstance(trials, (str, bytes)):
		return candidates
	run_carbon = _mapping(_mapping(result.get("carbon")).get("run_level"))
	for trial in trials:
		if not isinstance(trial, Mapping):
			continue
		trial_id = trial.get("trial_number")
		trial_status = _trial_status(trial)
		stages = trial.get("stage_history")
		if isinstance(stages, Sequence) and not isinstance(stages, (str, bytes)) and stages:
			for stage in stages:
				if not isinstance(stage, Mapping):
					continue
				candidate = _stage_candidate(
					result,
					trial,
					stage,
					trial_id,
					trial_status,
					metric_name,
					selected_trial,
					selected_fidelity,
					eligible,
					frontier,
					exclusions,
					run_carbon,
				)
				candidates.append(candidate)
		else:
			score = _optional_number(trial.get("score"))
			candidate_key = _candidate_key(
				trial_id,
				trial.get("fidelity_reached"),
			)
			candidates.append(
				CandidateResult(
					candidate_id=f"optuna:{trial_id}",
					trial_id=(
						trial_id if isinstance(trial_id, (int, str)) else None
					),
					model_family=_optional_string(
						trial.get("model_family", result.get("optuna_model_family"))
					),
					estimator_name=_optional_string(result.get("optuna_model_name")),
					source="optuna",
					fidelity=_optional_string(trial.get("fidelity_reached")),
					resource_allocation=None,
					status=trial_status,
					validation_score=score,
					metric_name=metric_name,
					duration_seconds=_optional_number(trial.get("duration")),
					energy_wh=None,
					energy_unit="Wh",
					energy_status="unavailable",
					energy_source=None,
					energy_scope=None,
					energy_method=None,
					carbon_gco2e=None,
					carbon_unit="gCO2e",
					carbon_status="unavailable",
					carbon_intensity_value=None,
					carbon_intensity_unit=None,
					carbon_intensity_gco2e_per_kwh=None,
					carbon_intensity_source=None,
					carbon_intensity_region=None,
					carbon_scope=None,
					carbon_calculation_method=None,
					carbon_underlying_energy_status="unavailable",
					carbon_underlying_energy_source=None,
					carbon_unavailable_reason=(
						"Candidate-level carbon is available only for recorded "
						"fidelity-stage energy."
					),
					promotion_status=_optional_string(
						trial.get("promotion_decision")
					),
					pruned=trial_status == "pruned",
					promoted=_promotion_observed(trial),
					pareto_eligible=False if analysis_available else None,
					pareto_frontier=False if analysis_available else None,
					pareto_exclusion_reason=exclusions.get(candidate_key),
					selected=(
						trial_id == selected_trial
						and trial.get("fidelity_reached") == selected_fidelity
						and selected_fidelity is not None
						and result.get("final_model_source") == "optuna"
					),
					failure_reason=_optional_string(
						trial.get("stop_reason", trial.get("error"))
					),
				)
			)
	return candidates


def _stage_candidate(
	result: Mapping[str, Any],
	trial: Mapping[str, Any],
	stage: Mapping[str, Any],
	trial_id: Any,
	trial_status: str,
	metric_name: str | None,
	selected_trial: Any,
	selected_fidelity: Any,
	eligible: set[tuple[str, str]],
	frontier: set[tuple[str, str]],
	exclusions: Mapping[tuple[str, str], str],
	run_carbon: Mapping[str, Any],
) -> CandidateResult:
	fidelity = _optional_string(stage.get("fidelity"))
	candidate_key = _candidate_key(trial_id, fidelity)
	carbon = _mapping(stage.get("carbon"))
	analysis_available = bool(_mapping(result.get("pareto_analysis")))
	stage_energy = _optional_number(stage.get("energy_wh"))
	energy_status = (
		str(stage.get("energy_status") or "unavailable")
		if stage_energy is not None
		else "unavailable"
	)
	if not carbon:
		reason = (
			"Underlying energy is unavailable."
			if stage_energy is None or energy_status == "unavailable"
			else run_carbon.get(
				"unavailable_reason",
				"Candidate-stage carbon was not recorded.",
			)
		)
	else:
		reason = carbon.get("unavailable_reason")
	validation_score = _optional_number(stage.get("validation_score"))
	promotion_status = _optional_string(stage.get("promotion_decision"))
	candidate_status = (
		"failed"
		if promotion_status == "failed"
		else "budget_limited"
		if str(stage.get("budget_status", "")).startswith(
			("deadline_reached", "fit_completed_after_deadline", "fit_failed_after_deadline")
		)
		else "completed"
		if validation_score is not None
		else trial_status
	)
	return CandidateResult(
		candidate_id=f"optuna:{trial_id}:{fidelity or 'unknown'}",
		trial_id=trial_id if isinstance(trial_id, (int, str)) else None,
		model_family=_optional_string(
			stage.get(
				"model_family",
				trial.get("model_family", result.get("optuna_model_family")),
			)
		),
		estimator_name=_optional_string(result.get("optuna_model_name")),
		source="optuna",
		fidelity=fidelity,
		resource_allocation=_mapping(stage.get("resource")) or None,
		status=candidate_status,
		validation_score=validation_score,
		metric_name=_optional_string(stage.get("quality_metric", metric_name)),
		duration_seconds=_optional_number(
			stage.get(
				"duration",
				_mapping(trial.get("stage_durations")).get(fidelity),
			)
		),
		energy_wh=stage_energy,
		energy_unit="Wh",
		energy_status=(
			energy_status
			if stage_energy is not None
			else "unavailable"
		),
		energy_source=_optional_string(stage.get("energy_source")),
		energy_scope=_optional_string(stage.get("energy_scope")),
		energy_method=_optional_string(stage.get("energy_method")),
		carbon_gco2e=_optional_number(carbon.get("carbon_gco2e")),
		carbon_unit=str(carbon.get("carbon_unit", "gCO2e")),
		carbon_status=str(carbon.get("carbon_status", "unavailable")),
		carbon_intensity_value=_optional_number(
			carbon.get(
				"carbon_intensity_value",
				run_carbon.get("carbon_intensity_value"),
			)
		),
		carbon_intensity_unit=_optional_string(
			carbon.get(
				"carbon_intensity_unit",
				run_carbon.get("carbon_intensity_unit"),
			)
		),
		carbon_intensity_gco2e_per_kwh=_optional_number(
			carbon.get(
				"carbon_intensity_gco2e_per_kwh",
				run_carbon.get("carbon_intensity_gco2e_per_kwh"),
			)
		),
		carbon_intensity_source=_optional_string(
			carbon.get(
				"carbon_intensity_source",
				run_carbon.get("carbon_intensity_source"),
			)
		),
		carbon_intensity_region=_optional_string(
			carbon.get(
				"carbon_intensity_region",
				run_carbon.get("carbon_intensity_region"),
			)
		),
		carbon_scope=_optional_string(carbon.get("carbon_scope")),
		carbon_calculation_method=_optional_string(
			carbon.get("calculation_method")
		),
		carbon_underlying_energy_status=str(
			carbon.get("energy_status", energy_status)
		),
		carbon_underlying_energy_source=_optional_string(
			carbon.get("energy_source", stage.get("energy_source"))
		),
		carbon_unavailable_reason=_optional_string(reason),
		promotion_status=promotion_status,
		pruned=trial_status == "pruned",
		promoted=(
			promotion_status.startswith("promoted_to_")
			if promotion_status is not None
			else None
		),
		pareto_eligible=(candidate_key in eligible) if analysis_available else None,
		pareto_frontier=(candidate_key in frontier) if analysis_available else None,
		pareto_exclusion_reason=exclusions.get(candidate_key),
		selected=(
			trial_id == selected_trial
			and fidelity == selected_fidelity
			and result.get("final_model_source") == "optuna"
		),
		failure_reason=_optional_string(
			stage.get("stop_reason", trial.get("stop_reason"))
		),
	)


def _pareto_payload(
	result: Mapping[str, Any],
	pareto_report: Any,
) -> dict[str, Any]:
	report = _mapping(pareto_report)
	if result.get("final_selection_method") == "flaml_budget_constrained":
		return {
			"available": False,
			"reason": result.get(
				"pareto_unavailable_reason",
				"No candidate-stage Pareto frontier was eligible for this run.",
			),
			"eligible_candidate_count": 0,
			"frontier_size": 0,
			"selected_trial": None,
			"selected_fidelity": None,
			"selected_candidate_id": None,
			"objective_names": None,
			"frontier_candidates": [],
			"analysis": report or None,
		}
	if not report:
		return {
			"available": False,
			"eligible_candidate_count": None,
			"frontier_size": None,
			"selected_trial": result.get("pareto_selected_trial"),
			"selected_fidelity": result.get("pareto_selected_fidelity"),
			"selected_candidate_id": None,
			"objective_names": result.get("final_selection_objectives"),
			"frontier_candidates": [],
			"analysis": None,
		}
	frontier_candidates: list[Mapping[str, Any]] = []
	strata = report.get("provenance_strata", [])
	if isinstance(strata, Sequence) and not isinstance(strata, (str, bytes)):
		for stratum in strata:
			if isinstance(stratum, Mapping):
				items = stratum.get("frontier_candidates", [])
				if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
					frontier_candidates.extend(
						item for item in items if isinstance(item, Mapping)
					)
	selected_trial = result.get("pareto_selected_trial")
	selected_fidelity = result.get("pareto_selected_fidelity")
	return {
		"available": True,
		"eligible_candidate_count": _mapping(
			report.get("candidate_accounting")
		).get("eligible_candidate_count"),
		"frontier_size": result.get(
			"pareto_frontier_size",
			sum(
				int(_mapping(stratum).get("frontier_count", 0))
				for stratum in strata
				if isinstance(stratum, Mapping)
			),
		),
		"selected_trial": selected_trial,
		"selected_fidelity": selected_fidelity,
		"selected_candidate_id": (
			f"optuna:{selected_trial}:{selected_fidelity}"
			if selected_trial is not None and selected_fidelity is not None
			else None
		),
		"objective_names": result.get("final_selection_objectives")
		or _mapping(report.get("methodology")).get("selection_objectives")
		or [
			value
			for value in (
				_mapping(report.get("methodology")).get("quality_objective"),
				_mapping(report.get("methodology")).get("energy_objective"),
			)
			if value is not None
		],
		"frontier_candidates": frontier_candidates,
		"analysis": report,
	}


def _pareto_ids(
	report: Mapping[str, Any],
	field: str,
) -> set[tuple[str, str]]:
	identifiers: set[tuple[str, str]] = set()
	for stratum in report.get("provenance_strata", []):
		if not isinstance(stratum, Mapping):
			continue
		items = stratum.get(field, [])
		if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
			continue
		for item in items:
			if isinstance(item, Mapping):
				identifiers.add(
					_candidate_key(item.get("trial_number"), item.get("fidelity"))
				)
	return identifiers


def _pareto_exclusions(
	report: Mapping[str, Any],
) -> dict[tuple[str, str], str]:
	exclusions: dict[tuple[str, str], str] = {}
	items = report.get("excluded_candidates", [])
	if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
		return exclusions
	for item in items:
		if not isinstance(item, Mapping):
			continue
		candidate = _mapping(item.get("candidate"))
		exclusions[
			_candidate_key(candidate.get("trial_number"), candidate.get("fidelity"))
		] = str(item.get("reason", "excluded"))
	return exclusions


def _candidate_key(trial_id: Any, fidelity: Any) -> tuple[str, str]:
	return (str(trial_id), str(fidelity or "unknown"))


def _trial_status(trial: Mapping[str, Any]) -> str:
	status = trial.get("status")
	if status is not None:
		return str(status).lower()
	state = str(trial.get("state", "")).lower()
	return {
		"complete": "completed",
		"pruned": "pruned",
		"fail": "failed",
	}.get(state, state or "unknown")


def _promotion_observed(trial: Mapping[str, Any]) -> bool | None:
	decision = trial.get("promotion_decision")
	if isinstance(decision, str):
		return decision.startswith("promoted_to_")
	decisions = _mapping(trial.get("promotion_decisions"))
	return (
		any(
			isinstance(value, str) and value.startswith("promoted_to_")
			for value in decisions.values()
		)
		if decisions
		else None
	)


def _telemetry_mapping(value: Any) -> dict[str, Any]:
	if is_dataclass(value) and not isinstance(value, type):
		return asdict(value)
	if isinstance(value, Mapping):
		return dict(value)
	return {}


def _mapping(value: Any) -> dict[str, Any]:
	return dict(value) if isinstance(value, Mapping) else {}


def _optional_number(value: Any) -> float | None:
	if isinstance(value, np.generic):
		value = value.item()
	if isinstance(value, bool) or not isinstance(value, Real):
		return None
	number = float(value)
	return number if math.isfinite(number) else None


def _optional_string(value: Any) -> str | None:
	return str(value) if value is not None else None
