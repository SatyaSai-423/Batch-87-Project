"""Budget-aware baseline training with FLAML."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from numbers import Real
from pathlib import Path
from typing import Any, Literal, Mapping

import pandas as pd
import psutil
from flaml import AutoML
from sklearn.model_selection import train_test_split
from automl.carbon import CarbonIntensity, carbon_from_energy_record
from automl.database import (
	DatabaseConfigurationError,
	DatabasePersistenceError,
	next_experiment_id,
	save_experiment,
)
from automl.dataset_identity import dataset_content_hash
from automl.logger import ExperimentLogger
from automl.mlflow_tracker import log_mlflow_run
from automl.metrics import calculate_metric
from automl.research_context import ResearchExecutionContext
from automl.optimizer import (
	OptunaConfig,
	ParetoSelectionError,
	SELECTION_QUALITY_TOLERANCE,
	analyze_pareto_candidates,
	fit_final_model,
	model_family,
	normalize_flaml_parameters,
	select_pareto_candidate,
	summarize_pareto_analysis,
	tune_selected_model,
)
from automl.telemetry import RunTelemetry, RunTelemetryCollector
from automl.result_contract import build_comparison_payload
from automl.task_type import TaskType, resolve_task_type
from automl.preprocessor import (
	DataPreprocessor,
	PREPROCESSING_FIT_SCOPE,
	PreprocessedModel,
)


LOGGER = logging.getLogger(__name__)
BASELINE_FLAML_OVERRUN_MARGIN_FRACTION = 0.2
BASELINE_FLAML_OVERRUN_MARGIN_MAX_SECONDS = 5.0
PARETO_SELECTION_RESERVE_SECONDS = 0.25
POST_TRAINING_RESERVE_FRACTION = 0.1
POST_TRAINING_RESERVE_MAX_SECONDS = 5.0
MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS = 30
COMPLETE_RESULT_POST_TRAINING_RESERVE_MIN_SECONDS = 4.0
COMPLETE_RESULT_POST_TRAINING_RESERVE_FRACTION = 0.15
MINIMUM_OPTUNA_SECONDS_PER_TRIAL = 2.0
COMPLETE_RESULT_OPTUNA_CANDIDATE_RESERVE_SECONDS = 6.0
COMPLETE_RESULT_SEARCH_SAFETY_MARGIN_SECONDS = 0.5
# Scale FLAML from a short viable search at 30 seconds to its capped share by
# 60 seconds, leaving the remaining budget for complete fidelity candidates.
COMPLETE_RESULT_MIN_FLAML_BUDGET_FRACTION = 0.1
COMPLETE_RESULT_FLAML_BUDGET_FRACTION = 0.6
COMPLETE_RESULT_FLAML_RAMP_SECONDS = 30.0
MINIMUM_FULL_FAMILY_FLAML_BUDGET_SECONDS = 5.0


class BudgetLimitedTrainingError(RuntimeError):
	"""The contribution workflow could not safely complete within its budget."""

	def __init__(self, reason: str) -> None:
		self.reason = reason
		super().__init__(f"Training incomplete: budget_limited ({reason}).")


class _TrainingBudgetClock:
	"""Track elapsed wall-clock time against the shared training deadline."""

	def now(self) -> float:
		return time.monotonic()

	def deadline(self, deadline: float) -> float:
		return deadline

	def checkpoint(
		self,
		operation: Callable[[], tuple[RunTelemetry, bool]],
	) -> tuple[RunTelemetry, bool]:
		return operation()


def _empty_optuna_result(status: str, enabled: bool) -> dict[str, Any]:
	return {
		"optuna_enabled": enabled,
		"optuna_status": status,
		"optuna_model_family": None,
		"optuna_model_name": None,
		"optuna_best_score": None,
		"optuna_best_params": {},
		"optuna_n_trials": 0,
		"optuna_trial_limit": 0,
		"optuna_completed_trials": 0,
		"optuna_pruned_trials": 0,
		"optuna_failed_trials": 0,
		"optuna_time": 0.0,
		"optuna_best_trial": None,
		"optuna_trials": [],
		"optuna_stop_reason": status,
	}


class AutoMLTrainer:
	"""Train a FLAML baseline and report its resource usage."""

	TIME_BUDGET = 30
	RANDOM_SEED = 42
	MAX_RANDOM_SEED = 2**32 - 1
	REPORTS_DIRECTORY = Path(__file__).resolve().parent.parent / "reports"

	def __init__(
		self,
		data: pd.DataFrame,
		target_column: str,
		dataset_name: str = "dataset",
		time_budget: int = TIME_BUDGET,
		dataset_source: str | None = None,
		random_seed: int = RANDOM_SEED,
		task_type: TaskType | str = "auto",
		deadline: float | None = None,
		operation_started_at: float | None = None,
		research_context: ResearchExecutionContext | None = None,
		algorithm_mode: Literal["baseline", "proposed"] = "proposed",
	) -> None:
		"""Initialize a trainer with a dataset and its target column."""
		if algorithm_mode not in ("baseline", "proposed"):
			raise ValueError("algorithm_mode must be 'baseline' or 'proposed'")
		if time_budget <= 0:
			raise ValueError("time_budget must be greater than zero")
		if (
			isinstance(random_seed, bool)
			or not isinstance(random_seed, int)
			or not 0 <= random_seed <= self.MAX_RANDOM_SEED
		):
			raise ValueError(
				f"random_seed must be an integer from 0 to {self.MAX_RANDOM_SEED}"
			)
		if not isinstance(data, pd.DataFrame):
			raise TypeError("data must be a pandas DataFrame")
		if target_column not in data.columns:
			raise ValueError(f"Target column not found: {target_column}")
		if data.empty:
			raise ValueError("The training dataset cannot be empty")
		if data[target_column].isna().any():
			raise ValueError("The target column cannot contain missing values")

		self.data = data.copy()
		self.target_column = target_column
		self.dataset_name = dataset_name
		self.dataset_source = dataset_source
		self.time_budget = time_budget
		self.random_seed = random_seed
		self.requested_task_type = task_type
		self.deadline = deadline
		self.operation_started_at = operation_started_at
		self.research_context = research_context
		self.algorithm_mode = algorithm_mode
		self.task_type = resolve_task_type(
			self.data[target_column],
			self.requested_task_type,
		)
		self.carbon_intensity = CarbonIntensity.from_environment()
		self._trained_model: Any | None = None
		self._preprocessor: DataPreprocessor | None = None
		self.telemetry_summary = RunTelemetry.unavailable()
		self.failure_diagnostic: dict[str, Any] | None = None

	@staticmethod
	def _detect_task_type(target: pd.Series) -> str:
		"""Infer whether a target represents a classification or regression task."""
		return resolve_task_type(target)

	def _split_data(self) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
		"""Split features and target into 80% train, 10% validation, 10% test."""
		features = self.data.drop(columns=[self.target_column])
		target = self.data[self.target_column]
		stratify = target if self.task_type == "classification" else None

		try:
			x_train, x_remaining, y_train, y_remaining = train_test_split(
				features,
				target,
				test_size=0.2,
				random_state=self.random_seed,
				stratify=stratify,
			)
			remaining_stratify = y_remaining if self.task_type == "classification" else None
			x_validation, x_test, y_validation, y_test = train_test_split(
				x_remaining,
				y_remaining,
				test_size=0.5,
				random_state=self.random_seed,
				stratify=remaining_stratify,
			)
		except ValueError as error:
			raise ValueError(f"Unable to create train/validation/test splits: {error}") from error

		return x_train, x_validation, x_test, y_train, y_validation, y_test

	def _data_split_id(
		self,
		x_train: pd.DataFrame,
		x_validation: pd.DataFrame,
		y_train: pd.Series,
		y_validation: pd.Series,
	) -> str:
		"""Identify the exact deterministic train/validation data used in this run."""
		digest = hashlib.sha256()
		digest.update(
			f"{self.dataset_name}|{self.target_column}|{self.random_seed}".encode(
				"utf-8"
			)
		)
		for name, values in (
			("x_train", x_train),
			("y_train", y_train),
			("x_validation", x_validation),
			("y_validation", y_validation),
		):
			digest.update(name.encode("utf-8"))
			digest.update(
				pd.util.hash_pandas_object(values, index=True).to_numpy().tobytes()
			)
		return f"sha256:{digest.hexdigest()}"

	def _raise_refit_budget_failure(
		self,
		*,
		optuna_result: dict[str, Any],
		budget_clock: _TrainingBudgetClock,
		training_deadline: float,
		required_final_time: float,
		reason: str,
		outcome_reason: str = "selected_candidate_refit_budget_insufficient",
	) -> None:
		remaining_global_time = training_deadline - budget_clock.now()
		deadline_reached = budget_clock.now() >= training_deadline
		optuna_result["optuna_status"] = "budget_limited_final_refit"
		if self.failure_diagnostic is not None:
			self.failure_diagnostic.update(
				{
					"optuna_status": "budget_limited_final_refit",
					"required_final_refit_time_seconds": required_final_time,
					"remaining_global_time_seconds": remaining_global_time,
					"deadline_reached": deadline_reached,
					"refit_gate_reason": reason,
				}
			)
		raise BudgetLimitedTrainingError(outcome_reason)

	def train(self) -> dict[str, Any]:
		"""Run FLAML model selection, budget-aware tuning, and final evaluation."""
		if self.research_context is not None:
			self.research_context.assert_active()
		workflow_started_at = self.operation_started_at or time.monotonic()
		if self.deadline is None:
			self.deadline = workflow_started_at + self.time_budget
		training_clock = _TrainingBudgetClock()
		collector: RunTelemetryCollector | None = None
		optuna_enabled = self.algorithm_mode == "proposed"
		if optuna_enabled:
			self.failure_diagnostic = {
				"diagnostic_type": "FAILURE DIAGNOSTIC",
				"mode": "contribution",
				"requested_training_budget_seconds": self.time_budget,
				"seed": self.random_seed,
				"dataset_content_hash": None,
				"split_identity": None,
				"metric": None,
				"flaml_status": None,
				"flaml_time_seconds": None,
				"flaml_budget_seconds": None,
				"optuna_status": "not_started",
				"optuna_trial_count": None,
				"optuna_completed_trials": None,
				"optuna_pruned_trials": None,
				"optuna_failed_trials": None,
				"optuna_time_seconds": None,
				"optuna_budget_status": None,
				"optuna_budget_exceeded": None,
				"optuna_budget_exceeded_reason": None,
				"optuna_stop_reason": None,
				"final_training_reserve_seconds": None,
				"required_final_refit_time_seconds": None,
				"remaining_global_time_seconds": None,
				"training_deadline_monotonic": None,
				"selection_deadline_monotonic": None,
				"deadline_reached": None,
				"selected_candidate": None,
				"pareto_candidate_count": None,
				"pareto_frontier_count": None,
				"selected_validation_score": None,
				"selected_candidate_energy": None,
				"selected_candidate_high_fidelity_duration_seconds": None,
				"held_out_test_metric": None,
			}
		try:
			collector = RunTelemetryCollector()
			collector.start()
		except Exception:
			LOGGER.warning("Run telemetry could not be started; continuing training.", exc_info=True)

		try:
			result = self._train_workflow(
				workflow_started_at,
				collector,
				training_clock,
			)
		except Exception as error:
			if self.failure_diagnostic is not None:
				self.failure_diagnostic["failure_type"] = type(error).__name__
				self.failure_diagnostic["failure_reason"] = (
					str(error) or type(error).__name__
				)
			raise
		finally:
			if collector is not None:
				try:
					self.telemetry_summary = collector.stop()
				except Exception:
					LOGGER.warning(
						"Run telemetry could not be finalized; preserving the training outcome.",
						exc_info=True,
					)
					self.telemetry_summary = RunTelemetry.unavailable()

		result["resource_telemetry"] = self.telemetry_summary
		self._attach_carbon_results(result)
		result["comparison"] = build_comparison_payload(result)
		training_compute_time = training_clock.now() - (
			(self.deadline or (workflow_started_at + self.time_budget))
			- self.time_budget
		)
		budget_exceeded = training_compute_time > self.time_budget
		result.update(
			{
				"training_compute_time": training_compute_time,
				"training_time": training_compute_time,
				"total_elapsed_time": training_clock.now() - workflow_started_at,
				"end_to_end_elapsed_time": training_clock.now() - workflow_started_at,
				"budget_status": (
					"fit_completed_after_deadline"
					if budget_exceeded
					else "within_budget"
				),
				"budget_exceeded": budget_exceeded,
				"budget_exceeded_reason": (
					"Training, evaluation, telemetry, and result construction "
					"completed after the global deadline."
					if budget_exceeded
					else None
				),
			}
		)
		result["comparison"] = build_comparison_payload(result)
		self.failure_diagnostic = None
		return result

	def _attach_carbon_results(self, result: dict[str, Any]) -> None:
		"""Add separately scoped carbon calculations without changing energy records."""
		run_carbon = carbon_from_energy_record(
			asdict(self.telemetry_summary),
			self.carbon_intensity,
			carbon_scope="run_level",
		)
		self.telemetry_summary = replace(
			self.telemetry_summary,
			carbon_gco2e=run_carbon.carbon_gco2e,
			carbon_status=run_carbon.carbon_status,
			carbon_intensity_value=run_carbon.carbon_intensity_value,
			carbon_intensity_unit=run_carbon.carbon_intensity_unit,
			carbon_intensity_gco2e_per_kwh=(
				run_carbon.carbon_intensity_gco2e_per_kwh
			),
			carbon_intensity_source=run_carbon.carbon_intensity_source,
			carbon_intensity_region=run_carbon.carbon_intensity_region,
			carbon_calculation_method=run_carbon.calculation_method,
			carbon_underlying_energy_status=run_carbon.energy_status,
			carbon_underlying_energy_source=run_carbon.energy_source,
			carbon_underlying_energy_scope=run_carbon.energy_scope,
			carbon_unavailable_reason=run_carbon.unavailable_reason,
			carbon_method=(
				run_carbon.unavailable_reason
				or "Calculated from measured or estimated energy and configured carbon intensity."
			),
		)
		result["resource_telemetry"] = self.telemetry_summary
		carbon_results = {"run_level": run_carbon.to_dict()}

		flaml_energy = result.get("flaml_energy")
		if isinstance(flaml_energy, Mapping):
			flaml_carbon = carbon_from_energy_record(
				flaml_energy,
				self.carbon_intensity,
				carbon_scope="flaml_aggregate_search",
			)
			carbon_results["flaml_aggregate_search"] = flaml_carbon.to_dict()

		trials = result.get("optuna_trials")
		if isinstance(trials, list):
			for trial in trials:
				if not isinstance(trial, dict):
					continue
				stage_history = trial.get("stage_history")
				if not isinstance(stage_history, list):
					continue
				for stage in stage_history:
					if (
						not isinstance(stage, dict)
						or stage.get("energy_wh") is None
						or stage.get("energy_status") == "unavailable"
					):
						continue
					stage["carbon"] = carbon_from_energy_record(
						stage,
						self.carbon_intensity,
						carbon_scope="candidate_fidelity_stage",
					).to_dict()

		selected_energy = {
			"energy_wh": result.get("pareto_selected_energy_wh"),
			"energy_status": result.get("pareto_selected_energy_status"),
			"energy_source": result.get("pareto_selected_energy_source"),
			"energy_scope": result.get("pareto_selected_energy_scope"),
			"energy_method": result.get("pareto_selected_energy_method"),
		}
		if (
			selected_energy["energy_wh"] is not None
			and selected_energy["energy_status"] != "unavailable"
		):
			selected_carbon = carbon_from_energy_record(
				selected_energy,
				self.carbon_intensity,
				carbon_scope="selected_candidate",
			).to_dict()
			result["pareto_selected_carbon"] = selected_carbon
			carbon_results["selected_candidate"] = selected_carbon

		final_refit_energy = result.get("final_refit_energy")
		if isinstance(final_refit_energy, Mapping):
			final_refit_carbon = carbon_from_energy_record(
				final_refit_energy,
				self.carbon_intensity,
				carbon_scope="final_refit",
			).to_dict()
			result["final_refit_carbon"] = final_refit_carbon
			carbon_results["final_refit"] = final_refit_carbon
		result["carbon"] = carbon_results

	def _train_workflow(
		self,
		workflow_started_at: float,
		telemetry_collector: RunTelemetryCollector | None = None,
		training_clock: _TrainingBudgetClock | None = None,
	) -> dict[str, Any]:
		"""Run the existing training workflow without telemetry lifecycle concerns."""
		optuna_enabled = self.algorithm_mode == "proposed"
		budget_clock = training_clock or _TrainingBudgetClock()
		budget_status = "within_budget"
		budget_exceeded_reason: str | None = None
		optuna_budget_status = "not_started"
		optuna_budget_exceeded = False
		optuna_budget_exceeded_reason: str | None = None
		flaml_energy = RunTelemetry.unavailable()
		pareto_analysis_summary: dict[str, Any] | None = None
		pareto_selection_metadata: dict[str, Any] = {
			"final_selection_method": "flaml",
		}

		def checkpoint_energy() -> tuple[RunTelemetry, bool]:
			if telemetry_collector is None:
				return RunTelemetry.unavailable(), False

			def perform_checkpoint() -> tuple[RunTelemetry, bool]:
				try:
					return telemetry_collector.checkpoint(), True
				except Exception:
					LOGGER.warning(
						"FLAML energy checkpoint is unavailable.",
						exc_info=True,
					)
					return RunTelemetry.unavailable(), False

			return budget_clock.checkpoint(perform_checkpoint)

		(
			x_train,
			x_validation,
			x_test,
			y_train,
			y_validation,
			y_test,
		) = self._split_data()
		data_split_id = self._data_split_id(
			x_train,
			x_validation,
			y_train,
			y_validation,
		)
		preprocessor = DataPreprocessor().fit(x_train)
		x_train = preprocessor.transform(x_train)
		x_validation = preprocessor.transform(x_validation)
		self._preprocessor = preprocessor
		metric = "accuracy" if self.task_type == "classification" else "r2"
		automl = AutoML()
		try:
			optuna_config = OptunaConfig.from_environment(
				enabled=optuna_enabled,
			)
		except ValueError as error:
			raise RuntimeError(
				"Contribution-mode Pareto selection failed: invalid Optuna configuration."
			) from error
		optuna_enabled = optuna_config.enabled
		minimum_optuna_candidate_reserve = (
			max(
				optuna_config.min_remaining_seconds,
				MINIMUM_OPTUNA_SECONDS_PER_TRIAL,
				COMPLETE_RESULT_OPTUNA_CANDIDATE_RESERVE_SECONDS,
			)
			if optuna_enabled
			and self.time_budget >= MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
			else 0.0
		)
		final_training_reserve = max(0.25, min(5.0, self.time_budget * 0.1))
		if self.time_budget >= MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS:
			post_training_reserve = min(
				POST_TRAINING_RESERVE_MAX_SECONDS,
				max(
					COMPLETE_RESULT_POST_TRAINING_RESERVE_MIN_SECONDS,
					self.time_budget
					* COMPLETE_RESULT_POST_TRAINING_RESERVE_FRACTION,
				),
			)
		else:
			post_training_reserve = min(
				POST_TRAINING_RESERVE_MAX_SECONDS,
				max(0.5, self.time_budget * POST_TRAINING_RESERVE_FRACTION),
			)
		selection_reserve = min(
			PARETO_SELECTION_RESERVE_SECONDS,
			max(
				0.0,
				self.time_budget
				- final_training_reserve
				- post_training_reserve,
			),
		)
		search_safety_margin = (
			COMPLETE_RESULT_SEARCH_SAFETY_MARGIN_SECONDS
			if self.time_budget >= MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
			else 0.0
		)
		flaml_overrun_margin = 0.0
		if self.time_budget >= MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS:
			flaml_overrun_margin = min(
				BASELINE_FLAML_OVERRUN_MARGIN_MAX_SECONDS,
				self.time_budget * BASELINE_FLAML_OVERRUN_MARGIN_FRACTION,
			)
		elif not optuna_enabled:
			flaml_overrun_margin = min(
				BASELINE_FLAML_OVERRUN_MARGIN_MAX_SECONDS,
				self.time_budget * BASELINE_FLAML_OVERRUN_MARGIN_FRACTION,
			)

		training_deadline = self.deadline or (
			workflow_started_at + self.time_budget
		)
		training_budget_started_at = training_deadline - self.time_budget
		selection_deadline = (
			training_deadline
			- final_training_reserve
			- post_training_reserve
		)
		if self.failure_diagnostic is not None:
			self.failure_diagnostic.update(
				{
					"requested_training_budget_seconds": self.time_budget,
					"seed": self.random_seed,
					"split_identity": data_split_id,
					"metric": metric,
					"flaml_status": "running",
					"optuna_status": "not_started",
					"final_training_reserve_seconds": final_training_reserve,
					"post_training_reserve_seconds": post_training_reserve,
					"minimum_optuna_candidate_reserve_seconds": (
						minimum_optuna_candidate_reserve
					),
					"flaml_overrun_margin_seconds": flaml_overrun_margin,
					"training_deadline_monotonic": training_deadline,
					"selection_deadline_monotonic": selection_deadline,
				}
			)
		remaining_before_flaml = training_deadline - budget_clock.now()
		minimum_search_reserve = (
			final_training_reserve
			+ post_training_reserve
			+ selection_reserve
			+ search_safety_margin
			+ minimum_optuna_candidate_reserve
			+ (
				flaml_overrun_margin
				if self.time_budget >= MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
				else 0.0
			)
		)
		if remaining_before_flaml < minimum_search_reserve + 0.1:
			raise BudgetLimitedTrainingError(
				"global_deadline_prevented_model_production"
			)
		maximum_search_time = (
			remaining_before_flaml - minimum_search_reserve
		)
		if self.time_budget >= MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS:
			flaml_budget_fraction = (
				min(
					COMPLETE_RESULT_FLAML_BUDGET_FRACTION,
					COMPLETE_RESULT_MIN_FLAML_BUDGET_FRACTION
					+ (
						self.time_budget
						- MINIMUM_COMPLETE_RESULT_BUDGET_SECONDS
					)
					* (
						COMPLETE_RESULT_FLAML_BUDGET_FRACTION
						- COMPLETE_RESULT_MIN_FLAML_BUDGET_FRACTION
					)
					/ COMPLETE_RESULT_FLAML_RAMP_SECONDS,
				)
				if optuna_enabled
				else 1.0
			)
			flaml_budget_limit = min(
				self.time_budget * flaml_budget_fraction,
				maximum_search_time,
			)
		else:
			flaml_budget_fraction = 0.7 if optuna_enabled else 1.0
			flaml_budget_limit = self.time_budget * flaml_budget_fraction
			if not optuna_enabled:
				flaml_budget_limit = remaining_before_flaml - (
					final_training_reserve
					+ post_training_reserve
					+ flaml_overrun_margin
				)
			flaml_budget_limit = min(
				flaml_budget_limit,
				maximum_search_time,
			)
		if flaml_budget_limit < 0.1:
			raise BudgetLimitedTrainingError(
				"global_deadline_prevented_model_production"
			)
		flaml_budget = min(
			flaml_budget_limit,
			remaining_before_flaml,
		)
		psutil.cpu_percent()
		_, flaml_boundary_established = checkpoint_energy()
		remaining_before_flaml = training_deadline - budget_clock.now()
		flaml_budget = min(
			flaml_budget,
			remaining_before_flaml - minimum_search_reserve,
		)
		if flaml_budget < 0.1:
			raise BudgetLimitedTrainingError(
				"global_deadline_prevented_model_production"
			)
		if self.failure_diagnostic is not None:
			self.failure_diagnostic["flaml_budget_seconds"] = flaml_budget
		flaml_trial_limit = min(5.0, max(0.1, flaml_budget * 0.25))
		flaml_fit_options: dict[str, Any] = {
			"task": self.task_type,
			"metric": metric,
			"time_budget": flaml_budget,
			"train_time_limit": flaml_trial_limit,
			"n_jobs": 1,
			"X_val": x_validation,
			"y_val": y_validation,
			"seed": self.random_seed,
		}
		if flaml_budget < MINIMUM_FULL_FAMILY_FLAML_BUDGET_SECONDS:
			flaml_fit_options["estimator_list"] = ["lgbm"]
		search_start = time.monotonic()
		flaml_interval_closed = False
		try:
			automl.fit(x_train, y_train, **flaml_fit_options)
			flaml_interval, flaml_checkpoint_succeeded = checkpoint_energy()
			flaml_interval_closed = True
			if flaml_boundary_established and flaml_checkpoint_succeeded:
				flaml_energy = flaml_interval
			flaml_search_time = time.monotonic() - search_start
			if self.failure_diagnostic is not None:
				self.failure_diagnostic.update(
					{
						"flaml_status": "completed",
						"flaml_time_seconds": flaml_search_time,
					}
				)
			flaml_validation_predictions = automl.predict(x_validation)
			flaml_selection_score = calculate_metric(
				y_validation,
				flaml_validation_predictions,
				self.task_type,
			)
			if budget_clock.now() > training_deadline:
				budget_status = "fit_completed_after_deadline"
				budget_exceeded_reason = (
					"FLAML search completed after the training deadline."
				)
		except Exception as error:
			if not flaml_interval_closed:
				checkpoint_energy()
			if self.failure_diagnostic is not None:
				self.failure_diagnostic["flaml_status"] = "failed"
			if budget_clock.now() >= training_deadline:
				raise BudgetLimitedTrainingError(
					"global_deadline_prevented_model_production"
				) from error
			raise RuntimeError(f"FLAML training failed: {error}") from error

		best_model_name = str(automl.best_estimator)
		self._trained_model = getattr(automl, "model", None)
		best_config = getattr(automl, "best_config", {})
		selected_model_family = model_family(best_model_name, self._trained_model)
		flaml_selected_model_family = selected_model_family
		required_final_time = final_training_reserve
		flaml_refit_estimate = getattr(automl, "best_config_train_time", None)
		if (
			isinstance(flaml_refit_estimate, Real)
			and not isinstance(flaml_refit_estimate, bool)
			and math.isfinite(float(flaml_refit_estimate))
			and flaml_refit_estimate > 0
		):
			required_final_time = max(
				required_final_time,
				float(flaml_refit_estimate),
			)
		if self.failure_diagnostic is not None:
			self.failure_diagnostic["flaml_selected_model_family"] = (
				selected_model_family
			)
		optuna_started_at = time.monotonic()
		if not optuna_enabled:
			optuna_result = _empty_optuna_result("disabled_by_configuration", enabled=False)
			optuna_budget_status = "disabled"
		elif selected_model_family is None:
			optuna_result = _empty_optuna_result("unsupported_model", enabled=True)
			optuna_budget_status = "unsupported_model"
		elif budget_clock.now() >= training_deadline:
			optuna_result = _empty_optuna_result("budget_exhausted", enabled=True)
			optuna_budget_status = "deadline_reached_before_search"
			optuna_budget_exceeded_reason = (
				"Training deadline reached before Optuna search."
			)
		else:
			remaining_budget = max(
				0.0,
				training_deadline
				- budget_clock.now()
				- required_final_time
				- selection_reserve
				- post_training_reserve
				- search_safety_margin,
			)
			if remaining_budget < max(
				optuna_config.min_remaining_seconds,
				0.1,
			):
				optuna_result = _empty_optuna_result(
					"insufficient_budget",
					enabled=True,
				)
				optuna_budget_status = "insufficient_budget"
			else:
				expected_trial_count = max(
					1,
					int(
						remaining_budget
						/ MINIMUM_OPTUNA_SECONDS_PER_TRIAL
					),
				)
				try:
					optuna_result = tune_selected_model(
						best_estimator=best_model_name,
						task_type=self.task_type,
						x_train=x_train,
						y_train=y_train,
						x_validation=x_validation,
						y_validation=y_validation,
						timeout=remaining_budget,
						deadline=(
							training_deadline
							- required_final_time
							- post_training_reserve
							- selection_reserve
							- search_safety_margin
						),
						overall_deadline=training_deadline,
						final_training_reserve=required_final_time,
						n_trials=optuna_config.n_trials,
						expected_trial_count=expected_trial_count,
						random_seed=self.random_seed,
						telemetry_collector=telemetry_collector,
						budget_now=budget_clock.now,
						telemetry_checkpoint=checkpoint_energy,
						data_split_id=data_split_id,
						post_search_reserve_seconds=(
							selection_reserve
							+ post_training_reserve
							+ search_safety_margin
						),
					)
					optuna_result["optuna_enabled"] = True
					optuna_result["optuna_requested_trial_limit"] = (
						optuna_config.n_trials
					)
					optuna_result["optuna_trial_limit"] = optuna_config.n_trials
					optuna_budget_status = str(
						optuna_result.get(
							"optuna_budget_status",
							"within_optuna_deadline",
						)
					)
					optuna_budget_exceeded = bool(
						optuna_result.get("optuna_budget_exceeded", False)
					)
					optuna_budget_exceeded_reason = optuna_result.get(
						"optuna_budget_exceeded_reason"
					)
					if self.failure_diagnostic is not None:
						self.failure_diagnostic.update(
							{
								"optuna_status": optuna_result.get("optuna_status"),
								"optuna_trial_count": optuna_result.get(
									"optuna_n_trials"
								),
								"optuna_completed_trials": optuna_result.get(
									"optuna_completed_trials"
								),
								"optuna_pruned_trials": optuna_result.get(
									"optuna_pruned_trials"
								),
								"optuna_failed_trials": optuna_result.get(
									"optuna_failed_trials"
								),
								"optuna_time_seconds": optuna_result.get(
									"optuna_time"
								),
								"optuna_budget_status": optuna_budget_status,
								"optuna_budget_exceeded": optuna_budget_exceeded,
								"optuna_budget_exceeded_reason": (
									optuna_budget_exceeded_reason
								),
								"optuna_stop_reason": optuna_result.get(
									"optuna_stop_reason"
								),
							}
						)
				except Exception as error:
					if self.failure_diagnostic is not None:
						self.failure_diagnostic["optuna_status"] = "failed"
					raise RuntimeError(
						"Contribution-mode Pareto selection failed: Optuna search "
						f"failed for {best_model_name}."
					) from error

		if self.failure_diagnostic is not None:
			self.failure_diagnostic.update(
				{
					"optuna_status": optuna_result.get("optuna_status"),
					"optuna_trial_count": optuna_result.get("optuna_n_trials"),
					"optuna_completed_trials": optuna_result.get(
						"optuna_completed_trials"
					),
					"optuna_pruned_trials": optuna_result.get(
						"optuna_pruned_trials"
					),
					"optuna_failed_trials": optuna_result.get(
						"optuna_failed_trials"
					),
					"optuna_time_seconds": optuna_result.get("optuna_time"),
					"optuna_budget_status": optuna_result.get(
						"optuna_budget_status",
						optuna_budget_status,
					),
					"optuna_budget_exceeded": optuna_result.get(
						"optuna_budget_exceeded",
						optuna_budget_exceeded,
					),
					"optuna_budget_exceeded_reason": optuna_result.get(
						"optuna_budget_exceeded_reason",
						optuna_budget_exceeded_reason,
					),
					"optuna_stop_reason": optuna_result.get(
						"optuna_stop_reason",
						optuna_budget_status,
					),
				}
			)

		if budget_clock.now() > training_deadline and budget_status == "within_budget":
			budget_status = "fit_completed_after_deadline"
			budget_exceeded_reason = (
				"Model-selection work completed after the training deadline."
			)

		if selected_model_family is not None:
			optuna_result["optuna_model_family"] = selected_model_family
			optuna_result["optuna_model_name"] = best_model_name

		final_training_time = 0.0
		final_model_parameters: Mapping[str, Any] = {}
		predictions: Any
		if isinstance(best_config, Mapping):
			final_model_parameters = dict(best_config)
		final_model_source = "flaml"
		budget_constrained_selection = False
		final_refit_energy = RunTelemetry.unavailable()
		if optuna_enabled:
			trials = optuna_result.get("optuna_trials", [])
			high_fidelity_durations = [
				float(trial["stage_durations"]["high"])
				for trial in trials
				if isinstance(trial, Mapping)
				and isinstance(trial.get("stage_durations"), Mapping)
				and trial["stage_durations"].get("high") is not None
			]
			required_final_time = float(
				optuna_result.get(
					"optuna_required_final_time_seconds",
					max(
						required_final_time,
						max(high_fidelity_durations, default=0.0) * 1.5,
					),
				)
			)
			refit_deadline = (
				training_deadline
				- required_final_time
				- post_training_reserve
			)
			if self.failure_diagnostic is not None:
				self.failure_diagnostic.update(
					{
						"required_final_refit_time_seconds": required_final_time,
						"selection_deadline_monotonic": refit_deadline,
					}
				)
			pareto_analysis = analyze_pareto_candidates(
				optuna_result,
				quality_tolerance=0.0,
				energy_tolerance=0.0,
				selection_objective="carbon",
				carbon_intensity=self.carbon_intensity,
			)
			if self.failure_diagnostic is not None:
				self.failure_diagnostic.update(
					{
						"pareto_candidate_count": pareto_analysis.eligible_count,
						"pareto_frontier_count": len(
							pareto_analysis.frontier_candidates
						),
					}
				)
			selected_candidate = None
			try:
				selected_candidate = select_pareto_candidate(pareto_analysis)
			except ParetoSelectionError as error:
				failed_trial_count = optuna_result.get(
					"optuna_failed_trials",
					0,
				)
				has_failed_trials = (
					isinstance(failed_trial_count, Real)
					and not isinstance(failed_trial_count, bool)
					and failed_trial_count > 0
				) or any(
					isinstance(trial, Mapping)
					and (
						trial.get("status") == "failed"
						or str(trial.get("state", "")).upper()
						in {"FAIL", "FAILED"}
					)
					for trial in trials
				)
				has_invalid_carbon_or_energy = any(
					any(
						token in str(getattr(excluded, "reason", "")).lower()
						for token in ("energy", "carbon", "provenance")
					)
					for excluded in pareto_analysis.excluded_candidates
				)
				budget_was_limited = (
					optuna_result.get("optuna_status")
					in {"budget_exhausted", "budget_limited", "insufficient_budget", "timeout"}
					or optuna_result.get("optuna_budget_status")
					in {
						"deadline_reached_before_search",
						"deadline_reached_during_preparation",
						"deadline_reached_before_stage",
						"fit_completed_after_optuna_deadline",
						"fit_failed_after_optuna_deadline",
						"insufficient_budget",
					}
					or optuna_result.get("optuna_post_search_deadline_exceeded")
					or any(
						isinstance(trial, Mapping)
						and (
							trial.get("status") == "budget_limited"
							or trial.get("budget_status")
							in {
								"deadline_reached_before_stage",
								"fit_completed_after_deadline",
								"fit_failed_after_deadline",
							}
						)
						for trial in trials
					)
				)
				if (
					budget_was_limited
					and not has_failed_trials
					and not has_invalid_carbon_or_energy
					and error.reason in {
						"all_candidates_failed_pruned_or_budget_limited_before_high_fidelity",
						"all_high_fidelity_candidates_failed_pruned_or_budget_limited",
						"no_high_fidelity_candidate",
					}
				):
					if self.failure_diagnostic is not None:
						self.failure_diagnostic.update(
							{
								"optuna_status": "budget_limited_no_eligible_candidate",
								"pareto_selection_failure": error.reason,
							}
						)
					budget_constrained_selection = True
					pareto_analysis_summary = summarize_pareto_analysis(
						pareto_analysis,
						production_model_selection_integration=True,
					)
					pareto_analysis_summary["methodology"][
						"selection_quality_tolerance"
					] = SELECTION_QUALITY_TOLERANCE
					pareto_selection_metadata = {
						"final_selection_method": "flaml_budget_constrained",
						"selection_reason": (
							"Optuna did not produce a completed eligible candidate "
							"within the available global budget."
						),
						"pareto_unavailable_reason": (
							"No candidate-stage Pareto frontier was eligible; the "
							"trained model uses the valid FLAML configuration."
						),
					}
					LOGGER.info(
						"Using the budget-constrained FLAML configuration because "
						"no completed eligible Pareto candidate was available (%s).",
						error.reason,
					)
				else:
					raise ParetoSelectionError(
						"Contribution-mode Pareto selection failed: "
						f"{error.reason}."
					) from error
			if (
				selected_candidate is not None
				and self.failure_diagnostic is not None
			):
				selected_trial = next(
					(
						trial
						for trial in trials
						if isinstance(trial, Mapping)
						and trial.get("trial_number")
						== selected_candidate.trial_number
					),
					None,
				)
				self.failure_diagnostic.update(
					{
						"selected_candidate": {
							"trial_number": selected_candidate.trial_number,
							"model_family": selected_candidate.model_family,
							"fidelity": selected_candidate.fidelity,
							"resource": dict(selected_candidate.resource),
						},
						"selected_validation_score": (
							selected_candidate.validation_score
						),
						"selected_candidate_high_fidelity_duration_seconds": (
							selected_trial.get("stage_durations", {}).get("high")
							if isinstance(selected_trial, Mapping)
							and isinstance(
								selected_trial.get("stage_durations"),
								Mapping,
							)
							else None
						),
						"selected_candidate_energy": {
							"energy_wh": selected_candidate.energy_wh,
							"energy_status": selected_candidate.energy_status,
							"energy_source": selected_candidate.energy_source,
							"energy_scope": selected_candidate.energy_scope,
							"energy_method": selected_candidate.energy_method,
							"energy_measurement_type": (
								selected_candidate.energy_measurement_type
							),
						},
						"selected_candidate_carbon": {
							"carbon_gco2e": selected_candidate.carbon_gco2e,
							"carbon_unit": selected_candidate.carbon_unit,
							"carbon_status": selected_candidate.carbon_status,
							"carbon_scope": selected_candidate.carbon_scope,
							"carbon_intensity_value": (
								selected_candidate.carbon_intensity_value
							),
							"carbon_intensity_unit": (
								selected_candidate.carbon_intensity_unit
							),
							"carbon_intensity_source": (
								selected_candidate.carbon_intensity_source
							),
							"carbon_intensity_region": (
								selected_candidate.carbon_intensity_region
							),
						},
					}
				)
			if not budget_constrained_selection:
				pareto_analysis_summary = summarize_pareto_analysis(
					pareto_analysis,
					production_model_selection_integration=True,
				)
				pareto_analysis_summary["methodology"][
					"selection_quality_tolerance"
				] = SELECTION_QUALITY_TOLERANCE
			if budget_clock.now() > refit_deadline:
				self._raise_refit_budget_failure(
					optuna_result=optuna_result,
					budget_clock=budget_clock,
					training_deadline=training_deadline,
					required_final_time=required_final_time,
					reason="post_search_selection_deadline_exceeded",
					outcome_reason=(
						"budget_constrained_model_refit_budget_insufficient"
						if budget_constrained_selection
						else "selected_candidate_refit_budget_insufficient"
					),
				)
			if budget_constrained_selection:
				if (
					selected_model_family is None
					or not isinstance(best_config, Mapping)
					or not isinstance(flaml_selection_score, Real)
					or isinstance(flaml_selection_score, bool)
					or not math.isfinite(float(flaml_selection_score))
				):
					raise RuntimeError(
						"Budget-constrained training cannot use the FLAML result: "
						"a valid model family, configuration, and validation score "
						"are required."
					)
				selected_parameters = normalize_flaml_parameters(
					selected_model_family,
					dict(best_config),
					self.task_type,
				)
			else:
				selected_parameters = dict(
					selected_candidate.trial_parameters or {}
				)
			remaining_global_time = training_deadline - budget_clock.now()
			if (
				remaining_global_time
				< required_final_time + post_training_reserve
				or budget_clock.now() >= training_deadline
			):
				self._raise_refit_budget_failure(
					optuna_result=optuna_result,
					budget_clock=budget_clock,
					training_deadline=training_deadline,
					required_final_time=required_final_time,
					reason=(
						"remaining_budget_insufficient"
						if remaining_global_time
						< required_final_time + post_training_reserve
						else "training_deadline_reached"
					),
					outcome_reason=(
						"budget_constrained_model_refit_budget_insufficient"
						if budget_constrained_selection
						else "selected_candidate_refit_budget_insufficient"
					),
				)
			final_start = time.monotonic()
			_, final_refit_boundary_established = checkpoint_energy()
			remaining_global_time = training_deadline - budget_clock.now()
			if (
				remaining_global_time
				< required_final_time + post_training_reserve
			):
				self._raise_refit_budget_failure(
					optuna_result=optuna_result,
					budget_clock=budget_clock,
					training_deadline=training_deadline,
					required_final_time=required_final_time,
					reason="refit_energy_checkpoint_consumed_reserve",
					outcome_reason=(
						"budget_constrained_model_refit_budget_insufficient"
						if budget_constrained_selection
						else "selected_candidate_refit_budget_insufficient"
					),
				)
			try:
				final_model = fit_final_model(
					best_estimator=(
						selected_model_family
						if budget_constrained_selection
						else best_model_name
					),
					task_type=self.task_type,
					parameters=selected_parameters,
					x_train=x_train,
					y_train=y_train,
					deadline=budget_clock.deadline(training_deadline),
					random_seed=self.random_seed,
				)
			except Exception as error:
				checkpoint_energy()
				optuna_result["optuna_status"] = "failed_final_training"
				optuna_result["optuna_error"] = str(error)
				if budget_clock.now() >= training_deadline:
					raise BudgetLimitedTrainingError(
						"global_deadline_prevented_model_production"
					) from error
				LOGGER.error(
					"Contribution-mode Pareto-selected model refit failed for %s.",
					best_model_name,
					exc_info=True,
				)
				raise RuntimeError(
					"Contribution-mode Pareto selection failed: "
					"selected_candidate_final_refit_failed."
				) from error
			final_refit_interval, final_refit_checkpoint_succeeded = (
				checkpoint_energy()
			)
			if (
				final_refit_boundary_established
				and final_refit_checkpoint_succeeded
			):
				final_refit_energy = final_refit_interval
			self._trained_model = final_model
			final_model_parameters = selected_parameters
			if budget_constrained_selection:
				final_model_source = "flaml"
			else:
				final_model_source = "optuna"
				pareto_selection_metadata = {
					"final_selection_method": "pareto",
					"final_selection_objectives": [
						"validation_quality_max",
						"candidate_stage_carbon_gco2e_min",
					],
					"pareto_selection_objective": (
						"maximize_validation_quality_minimize_candidate_stage_carbon"
					),
					"pareto_candidate_count": pareto_analysis.eligible_count,
					"pareto_frontier_size": len(
						pareto_analysis.frontier_candidates
					),
					"pareto_excluded_candidate_count": (
						pareto_analysis.excluded_count
					),
					"pareto_exclusion_counts_by_reason": (
						pareto_analysis_summary["candidate_accounting"][
							"exclusion_counts_by_reason"
						]
					),
					"pareto_selected_trial": selected_candidate.trial_number,
					"pareto_selected_model_family": (
						selected_candidate.model_family
					),
					"pareto_selected_validation_score": (
						selected_candidate.validation_score
					),
					"pareto_selected_carbon_gco2e": (
						selected_candidate.carbon_gco2e
					),
					"pareto_selected_carbon_unit": (
						selected_candidate.carbon_unit
					),
					"pareto_selected_carbon_status": (
						selected_candidate.carbon_status
					),
					"pareto_selected_carbon_scope": (
						selected_candidate.carbon_scope
					),
					"pareto_carbon_intensity": (
						dict(pareto_analysis.carbon_intensity)
						if pareto_analysis.carbon_intensity is not None
						else None
					),
					"pareto_selected_energy_wh": (
						selected_candidate.energy_wh
					),
					"pareto_selected_energy_status": (
						selected_candidate.energy_status
					),
					"pareto_selected_energy_source": (
						selected_candidate.energy_source
					),
					"pareto_selected_energy_scope": (
						selected_candidate.energy_scope
					),
					"pareto_selected_energy_method": (
						selected_candidate.energy_method
					),
					"pareto_selected_energy_measurement_type": (
						selected_candidate.energy_measurement_type
					),
					"pareto_selected_fidelity": selected_candidate.fidelity,
					"pareto_selected_resource": dict(
						selected_candidate.resource
					),
				}
			if budget_clock.now() > training_deadline:
				budget_status = "fit_completed_after_deadline"
				budget_exceeded_reason = (
					"Pareto-selected final model refit completed after the training deadline."
				)
		else:
			if selected_model_family is None:
				raise RuntimeError(
					"Baseline final refit failed: the FLAML-selected model family "
					"is unsupported by the existing refit machinery."
				)
			final_model_parameters = normalize_flaml_parameters(
				selected_model_family,
				dict(final_model_parameters),
				self.task_type,
			)
			remaining_global_time = training_deadline - budget_clock.now()
			if (
				remaining_global_time
				< required_final_time + post_training_reserve
			):
				raise BudgetLimitedTrainingError(
					"global_deadline_prevented_model_production"
				)
			final_start = time.monotonic()
			_, final_refit_boundary_established = checkpoint_energy()
			remaining_global_time = training_deadline - budget_clock.now()
			if (
				remaining_global_time
				< required_final_time + post_training_reserve
			):
				raise BudgetLimitedTrainingError(
					"global_deadline_prevented_model_production"
				)
			try:
				final_model = fit_final_model(
					best_estimator=selected_model_family,
					task_type=self.task_type,
					parameters=dict(final_model_parameters),
					x_train=x_train,
					y_train=y_train,
					deadline=budget_clock.deadline(training_deadline),
					random_seed=self.random_seed,
				)
			except Exception as error:
				checkpoint_energy()
				if budget_clock.now() >= training_deadline:
					raise BudgetLimitedTrainingError(
						"global_deadline_prevented_model_production"
					) from error
				LOGGER.error(
					"Baseline FLAML-selected model refit failed for %s.",
					best_model_name,
					exc_info=True,
				)
				raise RuntimeError(
					"Baseline final refit failed for FLAML-selected model "
					"family."
				) from error
			final_refit_interval, final_refit_checkpoint_succeeded = (
				checkpoint_energy()
			)
			if (
				final_refit_boundary_established
				and final_refit_checkpoint_succeeded
			):
				final_refit_energy = final_refit_interval
			self._trained_model = final_model

		final_training_time = time.monotonic() - final_start

		final_refit_validation_predictions = self._trained_model.predict(
			x_validation
		)
		final_refit_validation_score = float(
			calculate_metric(
				y_validation,
				final_refit_validation_predictions,
				self.task_type,
			)
		)

		training_compute_time = budget_clock.now() - training_budget_started_at
		budget_exceeded = training_compute_time > self.time_budget
		if budget_exceeded:
			budget_status = "fit_completed_after_deadline"
			if budget_exceeded_reason is None:
				budget_exceeded_reason = (
					"Training and final refit completed after the training deadline."
				)
		else:
			budget_status = "within_budget"
			budget_exceeded_reason = None

		held_out_evaluation_started_at = time.monotonic()
		x_test = preprocessor.transform(x_test)
		predictions = self._trained_model.predict(x_test)
		score = calculate_metric(
			y_test,
			predictions,
			self.task_type,
		)
		held_out_evaluation_time = (
			time.monotonic() - held_out_evaluation_started_at
		)
		cpu_usage = psutil.cpu_percent()
		ram_usage = psutil.virtual_memory().percent
		if self._trained_model is None:
			self._trained_model = automl
		self._trained_model = PreprocessedModel(preprocessor, self._trained_model)
		workflow_finished_at = time.monotonic()
		total_elapsed_time = workflow_finished_at - workflow_started_at
		optuna_result["optuna_time"] = float(
			optuna_result.get("optuna_time", time.monotonic() - optuna_started_at)
		)
		optuna_result.setdefault(
			"optuna_requested_trial_limit",
			optuna_config.n_trials if optuna_enabled else 0,
		)
		optuna_result.setdefault(
			"optuna_trial_limit",
			optuna_config.n_trials if optuna_enabled else 0,
		)
		optuna_result.setdefault(
			"optuna_stop_reason",
			optuna_budget_status,
		)
		optuna_result["optuna_enabled"] = optuna_enabled
		optuna_result["optuna_budget_status"] = optuna_budget_status
		optuna_result["optuna_budget_exceeded"] = optuna_budget_exceeded
		optuna_result["optuna_budget_exceeded_reason"] = (
			optuna_budget_exceeded_reason
		)
		optuna_result["budget_status"] = budget_status
		optuna_result["budget_exceeded"] = budget_exceeded
		optuna_result["budget_exceeded_reason"] = budget_exceeded_reason
		search_time = float(flaml_search_time)
		validation_score = final_refit_validation_score

		return {
			"dataset_name": self.dataset_name,
			"target_column": self.target_column,
			"task_type": self.task_type,
			"requested_task_type": self.requested_task_type,
			"resolved_task_type": self.task_type,
			"best_model_name": best_model_name,
			"final_model_name": best_model_name,
			"flaml_selected_model_family": flaml_selected_model_family,
			"final_model_family": selected_model_family or "unknown",
			"final_model_source": final_model_source,
			"final_model_params": final_model_parameters,
			**pareto_selection_metadata,
			**(
				{"pareto_analysis": pareto_analysis_summary}
				if pareto_analysis_summary is not None
				else {}
			),
			"score": float(score),
			"test_score": float(score),
			"test_metric": metric,
			"validation_score": validation_score,
			"final_refit_validation_score": final_refit_validation_score,
			"validation_metric": metric,
			"flaml_selection_score": float(flaml_selection_score),
			"metric_used": metric,
			"preprocessing_fit_scope": PREPROCESSING_FIT_SCOPE,
			"random_seed": self.random_seed,
			"search_time": search_time,
			"flaml_search_time": search_time,
			"flaml_time_budget": float(flaml_budget),
			"flaml_trial_limit": float(flaml_trial_limit),
			"flaml_overrun_margin_seconds": float(flaml_overrun_margin),
			"final_training_reserve_seconds": float(final_training_reserve),
			"post_training_reserve_seconds": float(post_training_reserve),
			"optuna_min_remaining_seconds": float(
				optuna_config.min_remaining_seconds
			),
			"optuna_minimum_candidate_reserve_seconds": float(
				minimum_optuna_candidate_reserve
			),
			"training_budget_definition": (
				"Global request wall time including preparation, search, final "
				"refit, held-out evaluation, telemetry, result construction, "
				"persistence, and tracking. For budgets of 30 seconds or more, "
				"FLAML is capped at an adaptive share of the request budget and "
				"candidate-search, final-result, and FLAML-overrun reserves are "
				"protected before search begins."
			),
			"training_mode": (
				"contribution" if optuna_enabled else "baseline"
			),
			"data_split_id": data_split_id,
			"flaml_energy": {
				"energy_wh": flaml_energy.energy_wh,
				"energy_status": flaml_energy.energy_status,
				"energy_source": flaml_energy.energy_source,
				"energy_scope": flaml_energy.energy_scope,
				"energy_method": flaml_energy.energy_method,
				"energy_unavailable_source": flaml_energy.energy_unavailable_source,
				"energy_unavailable_reason": flaml_energy.energy_unavailable_reason,
				"energy_fallback_source": flaml_energy.energy_fallback_source,
				"measurement_level": "aggregate_search",
				"measurement_boundary": (
					"Complete FLAML AutoML.fit() search operation; excludes "
					"validation prediction/scoring, Optuna, and final refit."
				),
				"candidate_energy_comparison_eligible": False,
			},
			"final_training_time": float(final_training_time),
			"final_refit_energy": {
				"energy_wh": final_refit_energy.energy_wh,
				"energy_status": final_refit_energy.energy_status,
				"energy_source": final_refit_energy.energy_source,
				"energy_scope": final_refit_energy.energy_scope,
				"energy_method": final_refit_energy.energy_method,
				"energy_unavailable_source": final_refit_energy.energy_unavailable_source,
				"energy_unavailable_reason": final_refit_energy.energy_unavailable_reason,
				"energy_fallback_source": final_refit_energy.energy_fallback_source,
				"measurement_level": "final_refit",
				"measurement_boundary": (
					"Final model refit operation only; excludes held-out "
					"evaluation and candidate-stage fits."
				),
			},
			"held_out_evaluation_time": float(held_out_evaluation_time),
			"total_elapsed_time": float(total_elapsed_time),
			"training_compute_time": float(training_compute_time),
			"training_time": float(training_compute_time),
			"cpu_usage": float(cpu_usage),
			"ram_usage": float(ram_usage),
			"time_budget": self.time_budget,
			"total_budget": self.time_budget,
			"train_samples": len(x_train),
			"validation_samples": len(x_validation),
			"test_samples": len(x_test),
			**optuna_result,
		}

	def _write_reports(self, result: dict[str, Any], experiment_id: str, timestamp: str) -> None:
		"""Write metrics and dataset split reports."""
		if self.research_context is not None:
			self.research_context.assert_active()
		reports_directory = (
			self.research_context.reports_dir
			if self.research_context is not None
			else self.REPORTS_DIRECTORY
		)
		reports_directory.mkdir(parents=True, exist_ok=True)
		report_mode = (
			"Proposed" if self.algorithm_mode == "proposed" else "Baseline"
		)
		metrics_report = f"""# BudgetAwareAutoML {report_mode} Metrics

| Metric | Value |
| --- | --- |
| Project title | BudgetAwareAutoML |
| Experiment ID | {experiment_id} |
| Timestamp | {timestamp} |
| Dataset name | {self.dataset_name} |
| Dataset content hash | {result.get('dataset_hash') or 'N/A'} |
| Dataset shape | {self.data.shape[0]} × {self.data.shape[1]} |
| Target column | {self.target_column} |
| Requested task type | {result['requested_task_type']} |
| Resolved task type | {result['resolved_task_type']} |
| Preprocessing fit scope | {result['preprocessing_fit_scope']} |
| Validation metric | {result['validation_metric']} |
| Final-refit validation score | {result['final_refit_validation_score']:.6f} |
| Pareto-selected candidate validation score | {result.get('pareto_selected_validation_score') if result.get('pareto_selected_validation_score') is not None else 'N/A'} |
| Test metric | {result['test_metric']} |
| Test score | {result['test_score']:.6f} |
| Selected model | {result['final_model_name']} |
| FLAML-selected model family | {result.get('flaml_selected_model_family', 'N/A')} |
| Selected model family | {result['final_model_family']} |
| Model source | {result['final_model_source']} |
| Selection method | {result['final_selection_method']} |
| Selected trial | {result.get('pareto_selected_trial', 'N/A')} |
| Selected fidelity | {result.get('pareto_selected_fidelity', 'N/A')} |
| Optuna validation score | {result['optuna_best_score'] if result['optuna_best_score'] is not None else 'N/A'} |
| Optuna status | {result['optuna_status']} |
| Optuna trials | {result['optuna_n_trials']} |
| Optuna trial limit | {result['optuna_trial_limit']} |
| Optuna stop reason | {result['optuna_stop_reason']} |
| Optuna time (seconds) | {result['optuna_time']:.6f} |
| Search time (seconds) | {result['search_time']:.6f} |
| Final training time (seconds) | {result['final_training_time']:.6f} |
| Training compute time (seconds) | {result['training_compute_time']:.6f} |
| Final-refit reserve (seconds) | {result['final_training_reserve_seconds']:.6f} |
| End-to-end time (seconds) | {result.get('end_to_end_elapsed_time', 'N/A')} |
| Budget status | {result['budget_status']} |
| Budget exceeded | {result['budget_exceeded']} |
| Budget exceeded reason | {result['budget_exceeded_reason'] or 'N/A'} |
| Optuna budget status | {result['optuna_budget_status']} |
| Optuna budget stop reason | {result['optuna_budget_exceeded_reason'] or 'N/A'} |
| CPU usage (%) | {result['cpu_usage']:.2f} |
| RAM usage (%) | {result['ram_usage']:.2f} |
| Run energy (Wh) | {result['resource_telemetry'].energy_wh if result['resource_telemetry'].energy_wh is not None else 'N/A'} |
| Run energy status | {result['resource_telemetry'].energy_status} |
| Run energy source | {result['resource_telemetry'].energy_source} |
| Unavailable energy source | {result['resource_telemetry'].energy_unavailable_source or 'N/A'} |
| Energy source unavailable reason | {result['resource_telemetry'].energy_unavailable_reason or 'N/A'} |
| Energy fallback source | {result['resource_telemetry'].energy_fallback_source or 'N/A'} |
| Run energy scope | {result['resource_telemetry'].energy_scope} |
| Run energy method | {result['resource_telemetry'].energy_method} |
| Run carbon-equivalent (gCO2e) | {result['carbon']['run_level']['carbon_gco2e'] if result['carbon']['run_level']['carbon_gco2e'] is not None else 'N/A'} |
| Run carbon status | {result['carbon']['run_level']['carbon_status']} |
| Carbon intensity | {result['carbon']['run_level']['carbon_intensity_value']} {result['carbon']['run_level']['carbon_intensity_unit'] or ''} |
| Carbon intensity source | {result['carbon']['run_level']['carbon_intensity_source'] or 'N/A'} |
| Carbon calculation method | {result['carbon']['run_level']['calculation_method']} |
| Carbon underlying energy | {result['carbon']['run_level']['energy_status']} / {result['carbon']['run_level']['energy_source']} |
| Carbon unavailable reason | {result['carbon']['run_level']['unavailable_reason'] or 'N/A'} |
| Total time budget (seconds) | {self.time_budget} |
| Random seed | {self.random_seed} |
"""
		split_total = result["train_samples"] + result["validation_samples"] + result["test_samples"]
		train_percentage = result["train_samples"] / split_total * 100
		validation_percentage = result["validation_samples"] / split_total * 100
		test_percentage = result["test_samples"] / split_total * 100
		split_report = f"""# BudgetAwareAutoML Dataset Split

| Metric | Value |
| --- | --- |
| Experiment ID | {experiment_id} |
| Timestamp | {timestamp} |
| Dataset name | {self.dataset_name} |
| Dataset shape | {self.data.shape[0]} × {self.data.shape[1]} |
| Target column | {self.target_column} |
| Total samples | {split_total} |
| Train samples | {result['train_samples']} |
| Validation samples | {result['validation_samples']} |
| Test samples | {result['test_samples']} |
| Train percentage | {train_percentage:.2f}% |
| Validation percentage | {validation_percentage:.2f}% |
| Test percentage | {test_percentage:.2f}% |
| Time budget (seconds) | {self.time_budget} |
| Random seed | {self.random_seed} |
"""
		metrics_path = (
			reports_directory / "metrics.md"
			if self.research_context is not None
			else reports_directory / "baseline_metrics.md"
		)
		split_path = (
			reports_directory / "split.md"
			if self.research_context is not None
			else reports_directory / "dataset_split.md"
		)
		metrics_path.write_text(metrics_report, encoding="utf-8")
		split_path.write_text(split_report, encoding="utf-8")

	def run(self) -> dict[str, Any]:
		"""Run the AutoML training workflow."""
		run_started_at = self.operation_started_at or time.monotonic()
		result = self.train()
		if self.research_context is None:
			experiment_id = next_experiment_id()
		else:
			experiment_id = (
				f"{self.research_context.condition_id}-"
				f"{self.research_context.attempt_id}"
			)
			result.update(
				{
					"study_id": self.research_context.study_id,
					"condition_id": self.research_context.condition_id,
					"attempt_id": self.research_context.attempt_id,
					"research_method": self.research_context.method,
				}
			)
		result["experiment_id"] = experiment_id
		result["run_id"] = experiment_id
		if self.dataset_source is not None and Path(self.dataset_source).is_file():
			result["dataset_hash"] = dataset_content_hash(self.dataset_source)
		else:
			result["dataset_hash"] = None
		result["comparison"] = build_comparison_payload(result)
		logger = ExperimentLogger(research_context=self.research_context)
		logger.log_experiment(
			self.dataset_name,
			self.target_column,
			result,
			random_seed=self.random_seed,
			time_budget=self.time_budget,
			experiment_id=experiment_id,
		)
		self._write_reports(result, experiment_id, logger.last_timestamp)
		database_error: Exception | None = None
		if self.research_context is None:
			try:
				saved = save_experiment(
					{
						"experiment_id": experiment_id,
						"timestamp": logger.last_timestamp,
						"dataset_name": self.dataset_name,
						"task_type": result["task_type"],
						"best_model_name": result["best_model_name"],
						"score": result["score"],
						"training_time": result["training_compute_time"],
						"cpu_usage": result["cpu_usage"],
						"ram_usage": result["ram_usage"],
						"target_column": self.target_column,
						"random_seed": self.random_seed,
						"time_budget": self.time_budget,
						"train_samples": result["train_samples"],
						"validation_samples": result["validation_samples"],
						"test_samples": result["test_samples"],
						"metric_used": result["metric_used"],
					}
				)
				if not saved:
					raise DatabasePersistenceError(
						"Experiment history rejected a duplicate experiment ID."
					)
			except (
				DatabaseConfigurationError,
				DatabasePersistenceError,
				ValueError,
			) as error:
				database_error = error

		report_directory = (
			self.research_context.reports_dir
			if self.research_context is not None
			else self.REPORTS_DIRECTORY
		)
		mlflow_tracking = log_mlflow_run(
			dataset_name=self.dataset_name,
			target_column=self.target_column,
			result=result,
			experiment_id=experiment_id,
			timestamp=logger.last_timestamp,
			random_seed=self.random_seed,
			time_budget=self.time_budget,
			training_data=self.data,
			dataset_source=self.dataset_source,
			model=self._trained_model,
			end_to_end_started_at=run_started_at,
			deadline=self.deadline,
			artifacts=(
				report_directory
				/ (
					"metrics.md"
					if self.research_context is not None
					else "baseline_metrics.md"
				),
				report_directory
				/ (
					"split.md"
					if self.research_context is not None
					else "dataset_split.md"
				),
			),
			research_context=self.research_context,
		)
		if database_error is not None:
			raise database_error
		result["experiment_id"] = experiment_id
		result["run_id"] = experiment_id
		result["mlflow_tracking"] = mlflow_tracking
		result["mlflow_run_id"] = (
			mlflow_tracking.get("run_id")
			if isinstance(mlflow_tracking, Mapping)
			else None
		)
		tracked_end_to_end_time = (
			mlflow_tracking.get("end_to_end_elapsed_time")
			if isinstance(mlflow_tracking, Mapping)
			else None
		)
		result["end_to_end_elapsed_time"] = (
			float(tracked_end_to_end_time)
			if tracked_end_to_end_time is not None
			else time.monotonic() - run_started_at
		)
		total_elapsed_time = time.monotonic() - run_started_at
		budget_exceeded = total_elapsed_time > self.time_budget
		result.update(
			{
				"total_elapsed_time": total_elapsed_time,
				"end_to_end_elapsed_time": total_elapsed_time,
				"budget_status": (
					"fit_completed_after_deadline"
					if budget_exceeded
					else "within_budget"
				),
				"budget_exceeded": budget_exceeded,
				"budget_exceeded_reason": (
					"Training, evaluation, telemetry, result persistence, and "
					"tracking completed after the global deadline."
					if budget_exceeded
					else None
				),
			}
		)
		self._write_reports(result, experiment_id, logger.last_timestamp)
		result["comparison"] = build_comparison_payload(result)
		if self.research_context is not None:
			logger.log_experiment(
				self.dataset_name,
				self.target_column,
				result,
				random_seed=self.random_seed,
				time_budget=self.time_budget,
				experiment_id=experiment_id,
			)
		return result
