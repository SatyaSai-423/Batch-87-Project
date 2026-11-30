"""Multi-fidelity resource allocation, promotion, and trial summaries."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from numbers import Real
from typing import Any

import numpy as np
from optuna.trial import FrozenTrial, TrialState

FIDELITY_LEVELS = (("low", 0.25), ("medium", 0.5), ("high", 1.0))
FIDELITY_STRATEGY = "successive_halving_median"
FIDELITY_PROMOTION_RULE = (
	"Promote when validation score is at least the same-fidelity median "
	"minus the configured tolerance; promote first candidates and continue "
	"promoting until the minimum comparison history is available; ties promote."
)
PROMOTION_POLICY = "median_with_tolerance"
PROMOTION_TOLERANCE = 1e-8
PROMOTION_MIN_HISTORY = 1
TRAINING_RESOURCE_PARAMETERS = {
	"lightgbm": "n_estimators",
	"xgboost": "n_estimators",
	"xgboost_limitdepth": "n_estimators",
	"catboost": "iterations",
	"random_forest": "n_estimators",
	"extra_trees": "n_estimators",
	"sgd": "max_iter",
	"logistic_l1": "max_iter",
}
MINIMUM_STAGE_START_SECONDS = 0.01
OPTUNA_STAGE_MEASUREMENT_BOUNDARY = (
	"One reached fidelity stage from its pre-stage telemetry checkpoint through "
	"estimator construction, fit, validation prediction, and score calculation; "
	"includes stage orchestration and the configured energy source scope."
)


def _parameters_at_fidelity(
	parameters: dict[str, Any],
	family: str,
	fidelity: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
	"""Scale a supported estimator's training resource for one fidelity stage."""
	resource_parameter = TRAINING_RESOURCE_PARAMETERS.get(family)
	fidelity_fraction = dict(FIDELITY_LEVELS).get(fidelity)
	if resource_parameter is None or fidelity_fraction is None:
		raise ValueError(f"Unsupported fidelity resource: {family}/{fidelity}")
	full_resource = parameters.get(resource_parameter)
	if not isinstance(full_resource, int) or full_resource < 1:
		raise ValueError(
			f"{family} requires a positive integer {resource_parameter} resource."
		)
	resource_value = max(1, int(np.ceil(full_resource * fidelity_fraction)))
	fidelity_parameters = dict(parameters)
	fidelity_parameters[resource_parameter] = resource_value
	resource = {
		"parameter": resource_parameter,
		"allocated": resource_value,
		"maximum": full_resource,
	}
	return fidelity_parameters, resource


def should_promote(
	score: float,
	previous_scores: list[float],
	*,
	tolerance: float = PROMOTION_TOLERANCE,
	minimum_history: int = PROMOTION_MIN_HISTORY,
) -> bool:
	"""Promote when the score is at least the median threshold, with a tiny margin.

	The deterministic baseline remains the same: first candidates and ties are kept.
	We only add a numerically tiny tolerance and a clear minimum-history guard so
	that a new fidelity stage does not prune too aggressively before enough scores
	have been observed.
	"""
	if not previous_scores:
		return True
	if len(previous_scores) < max(0, minimum_history):
		return True
	threshold = float(np.median(previous_scores))
	return score >= threshold - abs(tolerance)


def candidate_energy_comparison_issue(
	record: Mapping[str, Any],
) -> str | None:
	"""Return why a stage record cannot be used for future quality-energy comparison."""
	for field in (
		"trial_number",
		"model_family",
		"task_type",
		"fidelity",
		"resource",
		"validation_score",
		"quality_metric",
		"energy_status",
		"energy_source",
		"energy_scope",
		"energy_method",
		"energy_measurement_type",
		"measurement_boundary",
		"data_split_id",
	):
		if field not in record or record[field] is None:
			return f"Missing required candidate-energy field: {field}."
	if (
		isinstance(record["trial_number"], bool)
		or not isinstance(record["trial_number"], int)
		or record["trial_number"] < 0
	):
		return "Trial identity must be a non-negative integer."
	for field in (
		"model_family",
		"task_type",
		"fidelity",
		"quality_metric",
		"energy_source",
		"energy_scope",
		"energy_method",
		"measurement_boundary",
		"data_split_id",
	):
		if not isinstance(record[field], str) or not record[field].strip():
			return f"Candidate-energy field {field} must be a non-empty string."
	resource = record["resource"]
	if not isinstance(resource, Mapping) or not resource:
		return "Candidate resource identity is unavailable."
	if (
		not isinstance(resource.get("parameter"), str)
		or not resource["parameter"].strip()
		or isinstance(resource.get("allocated"), bool)
		or not isinstance(resource.get("allocated"), Real)
		or not math.isfinite(float(resource["allocated"]))
		or resource["allocated"] <= 0
		or isinstance(resource.get("maximum"), bool)
		or not isinstance(resource.get("maximum"), Real)
		or not math.isfinite(float(resource["maximum"]))
		or resource["maximum"] <= 0
	):
		return "Candidate resource allocation is invalid."
	if record["task_type"] not in {"classification", "regression"}:
		return "Candidate task type is unsupported."
	if record["fidelity"] not in dict(FIDELITY_LEVELS):
		return "Candidate fidelity level is unsupported."
	quality = record["validation_score"]
	if (
		isinstance(quality, bool)
		or not isinstance(quality, Real)
		or not math.isfinite(float(quality))
	):
		return "Validation quality must be a finite numeric value."
	status = record.get("energy_status")
	if status == "unavailable":
		return "Energy status is unavailable."
	energy = record.get("energy_wh")
	if energy is None:
		return "Energy value is unavailable."
	if (
		isinstance(energy, bool)
		or not isinstance(energy, Real)
		or not math.isfinite(float(energy))
	):
		return "Energy must be a finite numeric value."
	if energy < 0:
		return "Energy cannot be negative."
	expected_measurement_type = (
		"estimated"
		if status == "estimated"
		else "measured"
		if status in {"measured", "calculated"}
		else None
	)
	if expected_measurement_type is None:
		return "Energy status is not eligible for comparison."
	if record["energy_measurement_type"] != expected_measurement_type:
		return "Energy measurement type does not match energy status."
	return None


def _energy_method_comparison_key(record: Mapping[str, Any]) -> str:
	"""Normalize per-interval detail while retaining the calibration identity."""
	method = str(record["energy_method"])
	if record["energy_source"] == "calibrated_process_cpu":
		return method.split("; CPU ", maxsplit=1)[0]
	return method


def candidate_energy_records_comparable(
	first: Mapping[str, Any],
	second: Mapping[str, Any],
) -> bool:
	"""Check whether two stage records share the same explicit comparison strata."""
	if (
		candidate_energy_comparison_issue(first) is not None
		or candidate_energy_comparison_issue(second) is not None
	):
		return False
	return all(
		first[field] == second[field]
		for field in (
			"task_type",
			"fidelity",
			"quality_metric",
			"data_split_id",
			"energy_measurement_type",
			"energy_source",
			"energy_scope",
			"measurement_boundary",
		)
	) and _energy_method_comparison_key(first) == _energy_method_comparison_key(second)


def _best_training_iteration(estimator: Any, family: str) -> int | None:
	"""Return a fitted estimator's best iteration index when it exposes one."""
	attribute = (
		"best_iteration"
		if family in {"xgboost", "xgboost_limitdepth"}
		else "best_iteration_"
		if family == "lightgbm"
		else None
	)
	if attribute is None:
		return None
	value = getattr(estimator, attribute, None)
	if (
		not isinstance(value, bool)
		and isinstance(value, (int, np.integer))
		and value >= 0
	):
		return int(value)
	return None


def _used_training_resource(estimator: Any, family: str) -> int | None:
	"""Return observed executed resource, or None when execution is not observable."""
	if family in {"xgboost", "xgboost_limitdepth"}:
		get_booster = getattr(estimator, "get_booster", None)
		if not callable(get_booster):
			return None
		booster = get_booster()
		get_rounds = getattr(booster, "num_boosted_rounds", None)
		if not callable(get_rounds):
			return None
		value = get_rounds()
		if (
			not isinstance(value, bool)
			and isinstance(value, (int, np.integer))
			and value >= 0
		):
			return int(value)
		return None

	candidates = (
		("tree_count_",)
		if family == "catboost"
		else ("n_iter_",)
		if family in {"sgd", "logistic_l1"}
		else ("n_estimators_", "n_iter_")
		if family == "lightgbm"
		else ("n_estimators_", "n_iter_")
	)
	for attribute in candidates:
		value = getattr(estimator, attribute, None)
		if (
			not isinstance(value, bool)
			and isinstance(value, (int, np.integer))
			and value > 0
		):
			return int(value)
		if isinstance(value, np.ndarray) and value.size:
			resource_count = int(np.max(value))
			if resource_count > 0:
				return resource_count
		if attribute == "n_estimators_" and value is not None:
			try:
				return len(value)
			except TypeError:
				continue
	return None


def _trial_history(
	trials: list[FrozenTrial],
	family: str,
	*,
	deadline: float | None = None,
	budget_now: Callable[[], float] | None = None,
) -> list[dict[str, Any]]:
	history: list[dict[str, Any]] = []
	elapsed_time = 0.0
	best_so_far: float | None = None

	for trial in trials:
		if (
			deadline is not None
			and budget_now is not None
			and budget_now() >= deadline
		):
			break
		duration = trial.duration.total_seconds() if trial.duration is not None else 0.0
		elapsed_time += duration
		score = (
			float(trial.value)
			if trial.state == TrialState.COMPLETE
			and trial.value is not None
			and np.isfinite(trial.value)
			else None
		)
		if score is not None:
			best_so_far = score if best_so_far is None else max(best_so_far, score)
		stage_history = list(trial.user_attrs.get("stage_history", []))
		for stage in stage_history:
			resource = stage.get("resource") or {}
			maximum = resource.get("maximum")
			used = resource.get(
				"actual_resource_consumed",
				resource.get("used"),
			)
			if isinstance(maximum, (int, float, np.integer, np.floating)):
				stage["potential_full_fidelity_resource"] = float(maximum)
				if isinstance(used, (int, float, np.integer, np.floating)):
					stage["actual_resource_consumed"] = float(used)
					stage["resource_saved"] = max(
						0.0,
						float(maximum) - float(used),
					)
				else:
					stage["actual_resource_consumed"] = None
					stage["resource_saved"] = None
			else:
				stage["potential_full_fidelity_resource"] = None
				stage["actual_resource_consumed"] = None
				stage["resource_saved"] = None
		stage_energy_values = [stage.get("energy_wh") for stage in stage_history]
		trial_energy_wh: float | None = None
		trial_energy_aggregation_status = "no_reached_stage"
		valid_stage_energy = bool(stage_history) and all(
			isinstance(value, Real)
			and not isinstance(value, bool)
			and math.isfinite(float(value))
			and value >= 0
			and stage.get("energy_status") in {"measured", "calculated", "estimated"}
			and stage.get("energy_source")
			and stage.get("energy_scope")
			and stage.get("energy_method")
			for stage, value in zip(stage_history, stage_energy_values, strict=True)
		)
		if valid_stage_energy:
			first_stage = stage_history[0]
			first_method_key = _energy_method_comparison_key(first_stage)
			provenance_matches = all(
				stage.get("energy_source") == first_stage.get("energy_source")
				and stage.get("energy_scope") == first_stage.get("energy_scope")
				and stage.get("energy_status") == first_stage.get("energy_status")
				and _energy_method_comparison_key(stage) == first_method_key
				for stage in stage_history[1:]
			)
			if provenance_matches:
				trial_energy_wh = float(
					sum(float(value) for value in stage_energy_values)
				)
				trial_energy_aggregation_status = "complete"
			else:
				trial_energy_aggregation_status = "incompatible_provenance"
		elif stage_history:
			trial_energy_aggregation_status = "unavailable_or_invalid_stage"
		history.append(
			{
				"trial_number": int(trial.number),
				"state": trial.state.name,
				"status": trial.user_attrs.get(
					"status",
					"completed" if trial.state == TrialState.COMPLETE else trial.state.name.lower(),
				),
				"score": score,
				"duration": float(duration),
				"elapsed_time": float(elapsed_time),
				"best_so_far": best_so_far,
				"params": dict(trial.params),
				"model_family": family,
				"fidelity_reached": trial.user_attrs.get("fidelity_reached"),
				"validation_scores": dict(
					trial.user_attrs.get("validation_scores", {})
				),
				"stage_durations": dict(
					trial.user_attrs.get("stage_durations", {})
				),
				"stage_history": stage_history,
				"trial_energy_wh": trial_energy_wh,
				"trial_energy_aggregation_status": trial_energy_aggregation_status,
				"resources": dict(trial.user_attrs.get("resources", {})),
				"promotion_decisions": dict(
					trial.user_attrs.get("promotion_decisions", {})
				),
				"promotion_decision": trial.user_attrs.get("promotion_decision"),
				"stop_reason": trial.user_attrs.get("stop_reason"),
				"budget_status": trial.user_attrs.get("budget_status", "within_budget"),
				"promotion_policy": trial.user_attrs.get("promotion_policy", PROMOTION_POLICY),
				"promotion_tolerance": trial.user_attrs.get("promotion_tolerance", float(PROMOTION_TOLERANCE)),
				"minimum_comparison_count": trial.user_attrs.get("minimum_comparison_count", int(PROMOTION_MIN_HISTORY)),
			}
		)
	return history


def _summarize_multifidelity_trials(
	trials: list[dict[str, Any]],
) -> dict[str, float | None]:
	"""Compute search-efficiency summary fields for Optuna multi-fidelity histories."""
	completed = 0
	stopped = 0
	promoted = 0
	low_fidelity_stops = 0
	medium_fidelity_stops = 0
	high_fidelity_completions = 0
	resource_saved = 0.0
	potential_full = 0.0
	actual_consumed = 0.0
	resource_observations = 0
	resource_stages = 0
	resource_usage_complete = True
	total_candidates = len(trials)
	for trial in trials:
		status = str(trial.get("status", "")).lower()
		if status == "completed":
			completed += 1
		if status in {
			"pruned",
			"budget_limited",
			"failed",
			"fit_completed_after_deadline",
			"fit_failed_after_deadline",
		}:
			stopped += 1
		stage_history = trial.get("stage_history", [])
		promotion_decisions = trial.get("promotion_decisions", {})
		was_promoted = any(
			str(stage.get("promotion_decision", "")).startswith("promoted_to_")
			for stage in stage_history
		) or any(
			str(decision).startswith("promoted_to_")
			for decision in promotion_decisions.values()
		)
		if not was_promoted:
			was_promoted = str(
				trial.get("promotion_decision", "")
			).startswith("promoted_to_")
		if was_promoted:
			promoted += 1
		reached = str(trial.get("fidelity_reached") or "")
		if reached == "low":
			low_fidelity_stops += 1 if status != "completed" else 0
		elif reached == "medium":
			medium_fidelity_stops += 1 if status != "completed" else 0
		if reached == "high" and status == "completed":
			high_fidelity_completions += 1
		for stage in stage_history:
			maximum = stage.get("potential_full_fidelity_resource")
			used = stage.get("actual_resource_consumed")
			if isinstance(maximum, (int, float)):
				potential_full += float(maximum)
				resource_stages += 1
				if isinstance(used, (int, float)):
					actual_consumed += float(used)
					saved = max(0.0, float(maximum) - float(used))
					resource_saved += saved
					resource_observations += 1
				else:
					resource_usage_complete = False
			else:
				resource_usage_complete = False
	return {
		"multifidelity_total_candidates": float(len(trials)),
		"multifidelity_completed_candidates": float(completed),
		"multifidelity_stopped_candidates": float(stopped),
		"multifidelity_promoted_candidates": float(promoted),
		"multifidelity_low_fidelity_stops": float(low_fidelity_stops),
		"multifidelity_medium_fidelity_stops": float(medium_fidelity_stops),
		"multifidelity_high_fidelity_completions": float(high_fidelity_completions),
		"multifidelity_estimated_resource_saved": (
			float(resource_saved)
			if resource_stages and resource_usage_complete
			else None
		),
		"multifidelity_actual_resource_consumed": (
			float(actual_consumed)
			if resource_stages and resource_usage_complete
			else None
		),
		"multifidelity_potential_full_fidelity_resource": (
			float(potential_full) if resource_stages else None
		),
		"multifidelity_candidate_stop_rate": (
			float(stopped / total_candidates) if total_candidates else 0.0
		),
		"multifidelity_resource_avoidance_rate": (
			float(resource_saved / potential_full)
			if (
				resource_stages
				and resource_usage_complete
				and resource_observations
				and potential_full > 0.0
			)
			else None
		),
		"multifidelity_best_validation_score": (
			max(
				float(trial["score"])
				for trial in trials
				if isinstance(trial.get("score"), (int, float))
				and np.isfinite(trial.get("score"))
			)
			if any(
				isinstance(trial.get("score"), (int, float))
				and np.isfinite(trial.get("score"))
				for trial in trials
			)
			else None
		),
	}
