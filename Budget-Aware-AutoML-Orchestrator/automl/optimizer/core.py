"""Optuna study orchestration and fidelity-stage execution."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
from optuna.trial import TrialState
from sklearn.preprocessing import LabelEncoder

from automl.metrics import calculate_metric
from automl.telemetry import RunTelemetry, RunTelemetryCollector

from .config import OptunaConfig
from .fidelity import (
	FIDELITY_LEVELS,
	FIDELITY_PROMOTION_RULE,
	FIDELITY_STRATEGY,
	MINIMUM_STAGE_START_SECONDS,
	OPTUNA_STAGE_MEASUREMENT_BOUNDARY,
	PROMOTION_MIN_HISTORY,
	PROMOTION_POLICY,
	PROMOTION_TOLERANCE,
	TRAINING_RESOURCE_PARAMETERS,
	_best_training_iteration,
	_parameters_at_fidelity,
	_summarize_multifidelity_trials,
	_trial_history,
	_used_training_resource,
	should_promote,
)
from .model_families import (
	CLASSIFICATION_ONLY_FAMILIES,
	_create_estimator,
	candidate_early_stopping_fit_configuration,
	estimator_early_stopping_parameters,
	model_family,
)
from .refit import _empty_result
from .search_spaces import _suggest_parameters

LOGGER = logging.getLogger(__name__)


class _DeadlineReachedBeforeFit(Exception):
	"""Internal signal that a fidelity fit was not started before its deadline."""


def _fit_candidate(
	estimator: Any,
	family: str,
	x_train: Any,
	y_train: Any,
	x_validation: Any,
	y_validation: Any,
) -> None:
	if family == "lightgbm":
		from lightgbm import early_stopping

		fit_configuration = candidate_early_stopping_fit_configuration(
			family,
			estimator,
		)
		estimator.fit(
			x_train,
			y_train,
			eval_set=[(x_validation, y_validation)],
			callbacks=[
				early_stopping(
					stopping_rounds=fit_configuration["stopping_rounds"],
					verbose=False,
				)
			],
		)
	elif family == "catboost":
		fit_configuration = candidate_early_stopping_fit_configuration(
			family,
			estimator,
		)
		estimator.fit(
			x_train,
			y_train,
			eval_set=(x_validation, y_validation),
			early_stopping_rounds=fit_configuration["stopping_rounds"],
			verbose=False,
		)
	elif family in {"xgboost", "xgboost_limitdepth"}:
		estimator.fit(
			x_train,
			y_train,
			eval_set=[(x_validation, y_validation)],
			verbose=False,
		)
	else:
		estimator.fit(x_train, y_train)


def tune_selected_model(
	*,
	best_estimator: str,
	task_type: str,
	x_train: Any,
	y_train: Any,
	x_validation: Any,
	y_validation: Any,
	timeout: float,
	deadline: float | None = None,
	overall_deadline: float | None = None,
	final_training_reserve: float | None = None,
	n_trials: int = 20,
	expected_trial_count: int | None = None,
	random_seed: int = 42,
	telemetry_collector: RunTelemetryCollector | None = None,
	budget_now: Callable[[], float] | None = None,
	telemetry_checkpoint: Callable[[], tuple[RunTelemetry, bool]] | None = None,
	data_split_id: str | None = None,
	post_search_reserve_seconds: float = 0.0,
) -> dict[str, Any]:
	"""Tune the FLAML-selected estimator before a monotonic compute deadline."""
	started_at = time.monotonic()
	now_for_budget = budget_now or time.monotonic

	def effective_now() -> float:
		return now_for_budget()

	budget_started_at = effective_now()
	training_deadline = min(
		deadline if deadline is not None else budget_started_at + timeout,
		budget_started_at + timeout,
	)
	family = model_family(best_estimator)
	if family is None:
		result = _empty_result("unsupported_model", started_at, family)
		result["optuna_trial_limit"] = n_trials
		return result
	if task_type not in {"classification", "regression"}:
		raise ValueError(f"Unsupported task type: {task_type}")
	if family in CLASSIFICATION_ONLY_FAMILIES and task_type != "classification":
		raise ValueError(f"The {best_estimator} estimator only supports classification.")
	if timeout <= 0 or n_trials < 1:
		result = _empty_result("insufficient_budget", started_at, family)
		result["optuna_trial_limit"] = max(0, n_trials)
		return result
	if expected_trial_count is None:
		expected_trial_count = n_trials
	elif expected_trial_count < 1:
		raise ValueError("expected_trial_count must be greater than zero.")

	y_train_prepared = y_train
	y_validation_prepared = y_validation
	if family in {"xgboost", "xgboost_limitdepth"} and task_type == "classification":
		label_encoder = LabelEncoder().fit(y_train)
		y_train_prepared = label_encoder.transform(y_train)
		y_validation_prepared = label_encoder.transform(y_validation)
	remaining_timeout = training_deadline - effective_now()
	if remaining_timeout <= 0:
		result = _empty_result("budget_exhausted", started_at, family)
		result.update(
			{
				"optuna_trial_limit": n_trials,
				"optuna_stop_reason": "search_deadline_reached_during_preparation",
				"optuna_budget_status": "deadline_reached_during_preparation",
				"optuna_budget_exceeded": False,
				"optuna_budget_exceeded_reason": None,
			}
		)
		return result

	study = optuna.create_study(
		direction="maximize",
		sampler=optuna.samplers.TPESampler(seed=random_seed),
	)
	scores_by_fidelity: dict[str, list[float]] = {
		level: [] for level, _ in FIDELITY_LEVELS
	}
	stage_durations: dict[str, list[float]] = {
		level: [] for level, _ in FIDELITY_LEVELS
	}
	stage_resources: dict[str, list[int]] = {
		level: [] for level, _ in FIDELITY_LEVELS
	}

	def collect_checkpoint() -> tuple[RunTelemetry, bool]:
		if telemetry_checkpoint is not None:
			try:
				return telemetry_checkpoint()
			except Exception:
				LOGGER.warning(
					"Optuna stage energy checkpoint is unavailable.",
					exc_info=True,
				)
				return RunTelemetry.unavailable(), False
		if telemetry_collector is None:
			return RunTelemetry.unavailable(), False

		try:
			return telemetry_collector.checkpoint(), True
		except Exception:
			LOGGER.warning(
				"Optuna stage energy checkpoint is unavailable.",
				exc_info=True,
			)
			return RunTelemetry.unavailable(), False

	stop_reason: str | None = None
	candidate_started_at: dict[int, float] = {}
	candidate_overheads: list[float] = []

	def mark_stop_reason(reason: str) -> None:
		nonlocal stop_reason
		if stop_reason is None:
			stop_reason = reason

	def expected_stage_duration(
		fidelity: str,
		resource_value: int,
	) -> float:
		"""Estimate stage cost from prior fits, falling back to its budget share."""
		fidelity_index = next(
			index for index, (name, _) in enumerate(FIDELITY_LEVELS)
			if name == fidelity
		)
		if stage_durations[fidelity]:
			return max(
				MINIMUM_STAGE_START_SECONDS,
				float(np.median(stage_durations[fidelity])) * 1.25,
			)
		for previous_level, _ in reversed(FIDELITY_LEVELS[:fidelity_index]):
			if stage_durations[previous_level] and stage_resources[previous_level]:
				seconds_per_resource = float(
					np.median(stage_durations[previous_level])
				) / max(1, int(np.median(stage_resources[previous_level])))
				return max(
					MINIMUM_STAGE_START_SECONDS,
					seconds_per_resource * resource_value * 1.25,
				)
		total_resource_fraction = sum(fraction for _, fraction in FIDELITY_LEVELS)
		return max(
			MINIMUM_STAGE_START_SECONDS,
			max(0.0, training_deadline - effective_now())
			* dict(FIDELITY_LEVELS)[fidelity]
			/ total_resource_fraction
			/ max(1, expected_trial_count),
		)

	def expected_remaining_fidelity_time(
		parameters: Mapping[str, Any],
		start_index: int,
	) -> float:
		estimates: list[float] = []
		for fidelity, _ in FIDELITY_LEVELS[start_index:]:
			_, resource = _parameters_at_fidelity(parameters, family, fidelity)
			estimates.append(
				expected_stage_duration(fidelity, int(resource["allocated"]))
			)
		return sum(estimates)

	def required_refit_reserve() -> float:
		observed_high_fidelity_duration = max(
			stage_durations["high"],
			default=0.0,
		)
		return max(
			final_training_reserve or 0.0,
			observed_high_fidelity_duration * 1.5,
		)

	def has_safe_time_for_remaining_fidelities(
		parameters: Mapping[str, Any],
		start_index: int,
	) -> bool:
		remaining_fit_time = expected_remaining_fidelity_time(
			parameters,
			start_index,
		)
		if training_deadline - effective_now() < remaining_fit_time:
			return False
		if overall_deadline is None:
			return True
		required_refit_time = required_refit_reserve()
		return (
			overall_deadline - effective_now()
			>= remaining_fit_time
			+ required_refit_time
			+ post_search_reserve_seconds
		)

	def has_safe_time_to_start_fidelity(
		parameters: Mapping[str, Any],
		index: int,
		fidelity: str,
		resource_value: int,
	) -> bool:
		stage_estimate = expected_stage_duration(fidelity, resource_value)
		if training_deadline - effective_now() < stage_estimate:
			return False
		if overall_deadline is None:
			return True
		required_refit_time = required_refit_reserve()
		return (
			overall_deadline - effective_now()
			>= stage_estimate
			+ required_refit_time
			+ post_search_reserve_seconds
		)

	def has_safe_time_for_next_candidate() -> bool:
		low_resource = max(stage_resources["low"], default=1)
		low_stage_estimate = expected_stage_duration("low", low_resource)
		startup_overhead = max(
			MINIMUM_STAGE_START_SECONDS,
			float(np.median(candidate_overheads)) * 1.25
			if candidate_overheads
			else MINIMUM_STAGE_START_SECONDS,
		)
		required_candidate_time = low_stage_estimate + startup_overhead
		if training_deadline - effective_now() < required_candidate_time:
			return False
		if overall_deadline is None:
			return True
		return (
			overall_deadline - effective_now()
			>= required_candidate_time
			+ required_refit_reserve()
			+ post_search_reserve_seconds
		)

	def checkpoint_stage_energy(boundary_established: bool) -> dict[str, Any]:
		energy, checkpoint_succeeded = collect_checkpoint()
		if not checkpoint_succeeded:
			energy = RunTelemetry.unavailable()
		if not boundary_established:
			energy = RunTelemetry.unavailable()
		measurement_type = (
			"estimated"
			if energy.energy_status == "estimated"
			else "measured"
			if energy.energy_status in {"measured", "calculated"}
			else "unavailable"
		)
		return {
			"energy_wh": energy.energy_wh,
			"energy_status": energy.energy_status,
			"energy_source": energy.energy_source,
			"energy_scope": energy.energy_scope,
			"energy_method": energy.energy_method,
			"energy_unavailable_source": energy.energy_unavailable_source,
			"energy_unavailable_reason": energy.energy_unavailable_reason,
			"energy_fallback_source": energy.energy_fallback_source,
			"energy_measurement_type": measurement_type,
		}

	def stage_candidate_metadata(
		trial_number: int,
		fidelity: str,
		resource: dict[str, Any],
	) -> dict[str, Any]:
		return {
			"trial_number": int(trial_number),
			"model_family": family,
			"task_type": task_type,
			"fidelity": fidelity,
			"resource": resource,
			"quality_metric": "accuracy" if task_type == "classification" else "r2",
			"measurement_boundary": OPTUNA_STAGE_MEASUREMENT_BOUNDARY,
			"data_split_id": data_split_id,
		}

	def objective(trial: optuna.Trial) -> float:
		candidate_started_at[trial.number] = effective_now()
		if effective_now() >= training_deadline:
			trial.set_user_attr("status", "budget_limited")
			trial.set_user_attr("budget_status", "deadline_reached_before_stage")
			trial.set_user_attr("stop_reason", "deadline_reached_before_low")
			trial.set_user_attr("promotion_decision", "budget_limited_before_low")
			trial.set_user_attr("promotion_policy", PROMOTION_POLICY)
			trial.set_user_attr("promotion_tolerance", float(PROMOTION_TOLERANCE))
			trial.set_user_attr("minimum_comparison_count", int(PROMOTION_MIN_HISTORY))
			mark_stop_reason("search_deadline_reached")
			study.stop()
			raise optuna.TrialPruned("Training deadline reached before the trial.")

		parameters = _suggest_parameters(trial, family, task_type)
		validation_scores: dict[str, float] = {}
		resources: dict[str, dict[str, Any]] = {}
		per_stage_durations: dict[str, float] = {}
		stage_history: list[dict[str, Any]] = []
		promotion_decisions: dict[str, str] = {}
		trial.set_user_attr("status", "running")
		trial.set_user_attr("promotion_policy", PROMOTION_POLICY)
		trial.set_user_attr("promotion_tolerance", float(PROMOTION_TOLERANCE))
		trial.set_user_attr("minimum_comparison_count", int(PROMOTION_MIN_HISTORY))
		trial.set_user_attr("validation_scores", validation_scores)
		trial.set_user_attr("resources", resources)
		trial.set_user_attr("stage_durations", per_stage_durations)
		trial.set_user_attr("stage_history", stage_history)
		trial.set_user_attr("promotion_decisions", promotion_decisions)

		for index, (fidelity, _) in enumerate(FIDELITY_LEVELS):
			fidelity_parameters, resource = _parameters_at_fidelity(
				parameters,
				family,
				fidelity,
			)
			if not has_safe_time_to_start_fidelity(
				parameters,
				index,
				fidelity,
				int(resource["allocated"]),
			):
				trial.set_user_attr("status", "budget_limited")
				trial.set_user_attr(
					"budget_status",
					"deadline_reached_before_stage",
				)
				trial.set_user_attr("stop_reason", f"insufficient_budget_before_{fidelity}")
				trial.set_user_attr(
					"promotion_decision",
					f"budget_limited_before_{fidelity}",
				)
				mark_stop_reason("protected_reserve_blocked_fidelity")
				study.stop()
				raise optuna.TrialPruned(
					f"Insufficient protected time to start {fidelity} fidelity."
				)
			remaining = training_deadline - effective_now()
			expected_duration = expected_stage_duration(
				fidelity,
				int(resource["allocated"]),
			)
			if remaining < expected_duration:
				trial.set_user_attr("status", "budget_limited")
				trial.set_user_attr(
					"budget_status",
					"deadline_reached_before_stage",
				)
				trial.set_user_attr("stop_reason", f"insufficient_budget_before_{fidelity}")
				trial.set_user_attr("promotion_policy", "median_with_tolerance")
				trial.set_user_attr("promotion_decision", f"budget_limited_before_{fidelity}")
				mark_stop_reason("insufficient_time_for_fidelity")
				study.stop()
				raise optuna.TrialPruned(
					f"Insufficient time to start the {fidelity} fidelity stage."
				)

			stage_boundary_established = (
				telemetry_collector is not None or telemetry_checkpoint is not None
			)
			_, stage_boundary_succeeded = collect_checkpoint()
			stage_boundary_established = (
				stage_boundary_established and stage_boundary_succeeded
			)
			if not has_safe_time_to_start_fidelity(
				parameters,
				index,
				fidelity,
				int(resource["allocated"]),
			):
				trial.set_user_attr("status", "budget_limited")
				trial.set_user_attr(
					"budget_status",
					"deadline_reached_before_stage",
				)
				trial.set_user_attr(
					"stop_reason",
					f"insufficient_budget_before_{fidelity}",
				)
				trial.set_user_attr(
					"promotion_decision",
					f"budget_limited_before_{fidelity}",
				)
				mark_stop_reason("protected_reserve_blocked_fidelity")
				study.stop()
				raise optuna.TrialPruned(
					f"Insufficient safe time to start {fidelity} fidelity."
				)
			stage_started_at = time.monotonic()
			estimator: Any | None = None
			try:
				estimator = _create_estimator(
					family,
					task_type,
					fidelity_parameters,
					random_seed,
					early_stopping=True,
				)
				if effective_now() >= training_deadline:
					stage_duration = time.monotonic() - stage_started_at
					stage_energy = checkpoint_stage_energy(stage_boundary_established)
					stage_record = {
						**stage_candidate_metadata(trial.number, fidelity, resource),
						"validation_score": None,
						"duration": float(stage_duration),
						"promotion_decision": f"budget_limited_before_{fidelity}",
						"stop_reason": f"deadline_reached_before_{fidelity}_fit",
						"budget_status": "deadline_reached_before_stage",
						"deadline_crossed": True,
						**stage_energy,
					}
					stage_history.append(stage_record)
					trial.set_user_attr("stage_history", stage_history)
					trial.set_user_attr("status", "budget_limited")
					trial.set_user_attr(
						"budget_status",
						"deadline_reached_before_stage",
					)
					trial.set_user_attr(
						"stop_reason",
						f"deadline_reached_before_{fidelity}_fit",
					)
					trial.set_user_attr(
						"promotion_decision",
						f"budget_limited_before_{fidelity}",
					)
					mark_stop_reason("search_deadline_reached")
					study.stop()
					raise _DeadlineReachedBeforeFit
				fit_early_stopping = candidate_early_stopping_fit_configuration(
					family,
					estimator,
				)
				_fit_candidate(
					estimator,
					family,
					x_train,
					y_train_prepared,
					x_validation,
					y_validation_prepared,
				)
				predictions = estimator.predict(x_validation)
				score = float(
					calculate_metric(
						y_validation_prepared,
						predictions,
						task_type,
					)
				)
				if not np.isfinite(score):
					raise ValueError("The validation metric must be finite.")
			except _DeadlineReachedBeforeFit:
				raise optuna.TrialPruned(
					f"Training deadline reached before {fidelity} fit."
				)
			except Exception:
				stage_duration = time.monotonic() - stage_started_at
				deadline_crossed = effective_now() >= training_deadline
				stage_energy = checkpoint_stage_energy(stage_boundary_established)
				stage_history.append(
					{
						**stage_candidate_metadata(trial.number, fidelity, resource),
						"validation_score": None,
						"duration": float(stage_duration),
						"promotion_decision": "failed",
						"stop_reason": f"failed_during_{fidelity}",
						"budget_status": (
							"fit_failed_after_deadline"
							if deadline_crossed
							else "within_budget"
						),
						"deadline_crossed": deadline_crossed,
						**stage_energy,
					}
				)
				trial.set_user_attr("stage_history", stage_history)
				trial.set_user_attr("status", "failed")
				if deadline_crossed:
					trial.set_user_attr(
						"budget_status",
						"fit_failed_after_deadline",
					)
					mark_stop_reason("candidate_fit_overran_search_deadline")
					study.stop()
				trial.set_user_attr("stop_reason", f"failed_during_{fidelity}")
				raise

			stage_duration = time.monotonic() - stage_started_at
			deadline_crossed = effective_now() >= training_deadline
			stage_energy = checkpoint_stage_energy(stage_boundary_established)
			validation_scores[fidelity] = score
			per_stage_durations[fidelity] = float(stage_duration)
			actual_resource_consumed = (
				_used_training_resource(estimator, family)
				if estimator is not None
				else None
			)
			resource["actual_resource_consumed"] = actual_resource_consumed
			resource["used"] = actual_resource_consumed
			resource["best_iteration"] = (
				_best_training_iteration(estimator, family)
				if estimator is not None
				else None
			)
			resource["usage_observed"] = actual_resource_consumed is not None
			resources[fidelity] = resource
			trial.set_user_attr("fidelity_reached", fidelity)
			trial.set_user_attr("validation_scores", validation_scores)
			trial.set_user_attr("resources", resources)
			trial.set_user_attr("stage_durations", per_stage_durations)
			stage_record: dict[str, Any] = {
				**stage_candidate_metadata(trial.number, fidelity, resource),
				"estimator_early_stopping": {
					"enabled": bool(fit_early_stopping.get("enabled")),
					"estimator_parameters": (
						estimator_early_stopping_parameters(estimator)
					),
					"fit_parameters": fit_early_stopping,
				},
				"validation_score": score,
				"duration": float(stage_duration),
				"promotion_decision": None,
				"stop_reason": None,
				"budget_status": (
					"fit_completed_after_deadline"
					if deadline_crossed
					else "within_budget"
				),
				"deadline_crossed": deadline_crossed,
				**stage_energy,
			}
			stage_history.append(stage_record)
			trial.set_user_attr("stage_history", stage_history)
			scores_by_fidelity[fidelity].append(score)
			stage_durations[fidelity].append(stage_duration)
			stage_resources[fidelity].append(int(resource["allocated"]))

			if index == len(FIDELITY_LEVELS) - 1:
				trial.set_user_attr(
					"status",
					"fit_completed_after_deadline"
					if deadline_crossed
					else "completed",
				)
				if deadline_crossed:
					trial.set_user_attr(
						"budget_status",
						"fit_completed_after_deadline",
					)
				trial.set_user_attr("promotion_decision", "completed_at_high")
				return score

			if deadline_crossed:
				stage_record["promotion_decision"] = "stopped_after_deadline"
				stage_record["stop_reason"] = f"deadline_crossed_during_{fidelity}"
				trial.set_user_attr("stage_history", stage_history)
				trial.set_user_attr("status", "fit_completed_after_deadline")
				trial.set_user_attr(
					"budget_status",
					"fit_completed_after_deadline",
				)
				trial.set_user_attr(
					"stop_reason",
					f"deadline_crossed_during_{fidelity}",
				)
				trial.set_user_attr(
					"promotion_decision",
					"stopped_after_deadline",
				)
				mark_stop_reason("candidate_fit_reached_search_deadline")
				study.stop()
				raise optuna.TrialPruned(
					f"{fidelity.capitalize()} fit completed after the deadline."
				)

			next_fidelity = FIDELITY_LEVELS[index + 1][0]
			previous_same_fidelity = scores_by_fidelity[fidelity][:-1]
			if not should_promote(
				score,
				previous_same_fidelity,
				tolerance=PROMOTION_TOLERANCE,
				minimum_history=PROMOTION_MIN_HISTORY,
			):
				stage_record["promotion_decision"] = (
					f"stopped_below_{fidelity}_median"
				)
				stage_record["stop_reason"] = f"below_{fidelity}_median"
				trial.set_user_attr("status", "pruned")
				trial.set_user_attr("stop_reason", f"below_{fidelity}_median")
				promotion_decisions[fidelity] = f"stopped_below_{fidelity}_median"
				trial.set_user_attr("stage_history", stage_history)
				trial.set_user_attr("promotion_decisions", promotion_decisions)
				trial.set_user_attr(
					"promotion_decision",
					f"stopped_below_{fidelity}_median",
				)
				raise optuna.TrialPruned(
					f"Validation score did not meet the {fidelity} promotion threshold."
				)

			if not has_safe_time_for_remaining_fidelities(parameters, index + 1):
				stage_record["promotion_decision"] = (
					f"budget_limited_before_{next_fidelity}"
				)
				stage_record["stop_reason"] = (
					f"insufficient_budget_before_{next_fidelity}"
				)
				trial.set_user_attr("stage_history", stage_history)
				trial.set_user_attr("status", "budget_limited")
				trial.set_user_attr(
					"budget_status",
					"deadline_reached_before_stage",
				)
				trial.set_user_attr(
					"stop_reason",
					f"insufficient_budget_before_{next_fidelity}",
				)
				trial.set_user_attr(
					"promotion_decision",
					f"budget_limited_before_{next_fidelity}",
				)
				mark_stop_reason("protected_reserve_blocked_promotion")
				study.stop()
				raise optuna.TrialPruned(
					f"Insufficient time to promote to {next_fidelity} fidelity."
				)

			stage_record["promotion_decision"] = f"promoted_to_{next_fidelity}"
			promotion_decisions[fidelity] = f"promoted_to_{next_fidelity}"
			trial.set_user_attr("stage_history", stage_history)
			trial.set_user_attr("promotion_decisions", promotion_decisions)
			trial.set_user_attr(
				"promotion_decision",
				f"promoted_to_{next_fidelity}",
			)

	try:
			remaining_timeout = max(0.0, training_deadline - effective_now())
			if remaining_timeout <= 0:
				result = _empty_result("budget_exhausted", started_at, family)
				result.update(
					{
						"optuna_trial_limit": n_trials,
						"optuna_stop_reason": "search_deadline_reached_before_optimize",
					}
				)
				return result

			def stop_after_budget_deadline(
				study: optuna.Study,
				trial: optuna.trial.FrozenTrial,
			) -> None:
				trial_started = candidate_started_at.pop(trial.number, None)
				if trial_started is not None:
					stage_time = sum(
						float(duration)
						for duration in trial.user_attrs.get(
							"stage_durations",
							{},
						).values()
					)
					candidate_overheads.append(
						max(0.0, effective_now() - trial_started - stage_time)
					)
				if effective_now() >= training_deadline:
					mark_stop_reason("search_deadline_reached")
					study.stop()
					return
				if trial.number + 1 >= n_trials:
					mark_stop_reason("trial_limit_reached")
					return
				if not has_safe_time_for_next_candidate():
					mark_stop_reason("insufficient_safe_time_for_next_candidate")
					study.stop()

			study.optimize(
				objective,
				n_trials=n_trials,
				timeout=None,
				catch=(Exception,),
				gc_after_trial=True,
				show_progress_bar=False,
				callbacks=[stop_after_budget_deadline],
			)
	except Exception as error:
		LOGGER.warning(
			"Optuna optimization failed for %s: %s",
			best_estimator,
			error,
			exc_info=True,
		)

	trials = study.get_trials(deepcopy=False)
	complete_trials = [trial for trial in trials if trial.state == TrialState.COMPLETE]
	optuna_deadline_crossed = any(
		trial.user_attrs.get("budget_status")
		in {"fit_completed_after_deadline", "fit_failed_after_deadline"}
		for trial in trials
	)
	budget_limited_trials = [
		trial
		for trial in trials
		if trial.user_attrs.get("status") == "budget_limited"
	]
	if any(
		trial.user_attrs.get("budget_status") == "fit_failed_after_deadline"
		for trial in trials
	):
		optuna_budget_status = "fit_failed_after_optuna_deadline"
	elif optuna_deadline_crossed:
		optuna_budget_status = "fit_completed_after_optuna_deadline"
	elif budget_limited_trials:
		optuna_budget_status = "deadline_reached_before_stage"
	else:
		optuna_budget_status = "within_optuna_deadline"
	budget_limited_trials = [
		trial
		for trial in trials
		if trial.user_attrs.get("status") == "budget_limited"
	]
	optuna_elapsed = time.monotonic() - started_at
	effective_optuna_elapsed = effective_now() - budget_started_at
	if complete_trials:
		status = "completed"
	elif budget_limited_trials:
		status = "budget_limited"
	elif effective_optuna_elapsed >= timeout:
		status = "timeout"
	else:
		status = "failed"
	if stop_reason is None:
		if effective_now() >= training_deadline:
			stop_reason = "search_deadline_reached"
		elif len(trials) >= n_trials:
			stop_reason = "trial_limit_reached"
		elif budget_limited_trials:
			stop_reason = "protected_reserve_blocked_stage"
		else:
			stop_reason = "study_stopped"
	post_search_deadline: float | None = None
	required_final_time: float | None = None
	if overall_deadline is not None and final_training_reserve is not None:
		high_fidelity_durations = [
			float(durations["high"])
			for trial in trials
			if isinstance(
				(durations := trial.user_attrs.get("stage_durations")),
				dict,
			)
			and durations.get("high") is not None
		]
		required_final_time = max(
			final_training_reserve,
			max(high_fidelity_durations, default=0.0) * 1.5,
		)
		post_search_deadline = (
			overall_deadline
			- required_final_time
			- post_search_reserve_seconds
		)
	post_search_deadline_exceeded = (
		post_search_deadline is not None
		and effective_now() > post_search_deadline
	)
	trial_history = (
		[]
		if post_search_deadline_exceeded
		else _trial_history(
			trials,
			family,
			deadline=post_search_deadline,
			budget_now=effective_now,
		)
	)
	if (
		post_search_deadline is not None
		and (
			len(trial_history) < len(trials)
			or effective_now() > post_search_deadline
		)
	):
		post_search_deadline_exceeded = True
	result = {
		"optuna_status": status,
		"optuna_model_family": family,
		"optuna_model_name": best_estimator,
		"optuna_best_score": None,
		"optuna_best_params": {},
		"optuna_n_trials": len(trials),
		"optuna_trial_limit": n_trials,
		"optuna_completed_trials": len(complete_trials),
		"optuna_pruned_trials": sum(trial.state == TrialState.PRUNED for trial in trials),
		"optuna_failed_trials": sum(trial.state == TrialState.FAIL for trial in trials),
		"optuna_time": float(optuna_elapsed),
		"optuna_best_trial": None,
		"optuna_trials": trial_history,
		"optuna_stop_reason": stop_reason,
		"optuna_post_search_deadline_exceeded": (
			post_search_deadline_exceeded
		),
		"optuna_post_search_deadline_monotonic": post_search_deadline,
		"optuna_required_final_time_seconds": required_final_time,
		"optuna_budget_status": optuna_budget_status,
		"optuna_budget_exceeded": optuna_deadline_crossed,
		"optuna_budget_exceeded_reason": (
			"An Optuna fidelity-stage operation crossed the Optuna deadline."
			if optuna_deadline_crossed
			else None
		),
		"fidelity_strategy": FIDELITY_STRATEGY,
		"fidelity_levels": {
			level: {
				"resource_fraction": fraction,
				"resource_parameter": TRAINING_RESOURCE_PARAMETERS[family],
			}
			for level, fraction in FIDELITY_LEVELS
		},
		"promotion_rule": FIDELITY_PROMOTION_RULE,
	}
	if complete_trials and not post_search_deadline_exceeded:
		best_trial = study.best_trial
		result["optuna_best_score"] = float(best_trial.value)
		result["optuna_best_params"] = dict(best_trial.params)
		result["optuna_best_trial"] = int(best_trial.number)
	if (
		post_search_deadline is not None
		and effective_now() > post_search_deadline
	):
		result["optuna_post_search_deadline_exceeded"] = True
	return result
