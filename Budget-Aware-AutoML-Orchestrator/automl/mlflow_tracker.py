"""MLflow configuration and best-effort experiment tracking."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import platform
import sys
import threading
import time
from dataclasses import asdict, dataclass, is_dataclass
from importlib.metadata import PackageNotFoundError, version
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import pandas as pd

from automl.dataset_identity import dataset_content_hash
from automl.optimizer import (
	FIDELITY_LEVELS,
	FIDELITY_PROMOTION_RULE,
	FIDELITY_STRATEGY,
	PROMOTION_MIN_HISTORY,
	PROMOTION_POLICY,
	PROMOTION_TOLERANCE,
	TRAINING_RESOURCE_PARAMETERS,
	_summarize_multifidelity_trials,
)
from automl.optimizer.model_families import estimator_early_stopping_parameters
from automl.preprocessor import PREPROCESSING_FIT_SCOPE
from automl.research_context import ResearchExecutionContext


LOGGER = logging.getLogger(__name__)
RESEARCH_MANIFEST_ARTIFACT_PATH = "research/run_manifest.json"
OPTIONAL_ARTIFACT_RESERVE_SECONDS = 1.0
OPTIONAL_MODEL_ARTIFACT_RESERVE_SECONDS = 20.0
WINDOWS_MAX_PATH_LENGTH = 260
# Directory creation has a stricter limit than ordinary file paths.
WINDOWS_MAX_DIRECTORY_PATH_LENGTH = WINDOWS_MAX_PATH_LENGTH - 12
_MLFLOW_TRACKING_LOCK = threading.RLock()


def has_reproducibility_manifest(
	tracking_result: Mapping[str, Any] | None,
) -> bool:
	"""Return whether MLflow confirmed logging the canonical research manifest."""
	return bool(
		isinstance(tracking_result, Mapping)
		and tracking_result.get("run_id")
		and tracking_result.get("research_manifest_status") == "logged"
		and tracking_result.get("research_manifest_artifact_path")
		== RESEARCH_MANIFEST_ARTIFACT_PATH
	)


def _json_compatible(value: Any) -> Any:
	"""Convert estimator and optimizer values to MLflow artifact-safe JSON data."""
	return json.loads(json.dumps(value, default=str, allow_nan=False))


def _normalize_tracking_uri(uri: str) -> str:
	"""Convert local filesystem paths to file URIs, including Windows drive paths."""
	parsed_uri = urlparse(uri)
	if parsed_uri.scheme and len(parsed_uri.scheme) > 1:
		return uri
	return Path(uri).expanduser().resolve().as_uri()


def _local_tracking_path(uri: str) -> Path | None:
	"""Resolve a local MLflow tracking URI to its filesystem path."""
	parsed_uri = urlparse(uri)
	if parsed_uri.scheme == "file":
		path = url2pathname(unquote(parsed_uri.path))
		if parsed_uri.netloc:
			path = f"\\\\{parsed_uri.netloc}{path}"
		return Path(path).resolve()
	if parsed_uri.scheme and len(parsed_uri.scheme) > 1:
		return None
	return Path(uri).expanduser().resolve()


def _windows_path_length(path: Path) -> int:
	"""Return a path's length in Windows UTF-16 code units."""
	return len(str(path).encode("utf-16-le", errors="surrogatepass")) // 2


def _validate_windows_mlflow_paths(
	tracking_path: Path | None,
	experiment_id: str,
	*,
	dataset_input: bool,
	optuna_artifacts: bool,
) -> None:
	"""Reject local FileStore paths that cannot fit within Windows path limits."""
	if os.name != "nt" or tracking_path is None:
		return

	run_path = tracking_path / experiment_id / ("0" * 32)
	paths: list[tuple[Path, int]] = []
	if dataset_input:
		paths.append(
			(
				run_path / "inputs" / ("0" * 32),
				WINDOWS_MAX_DIRECTORY_PATH_LENGTH,
			)
		)
	if optuna_artifacts:
		paths.extend(
			(
				run_path / "artifacts" / "optuna" / filename,
				WINDOWS_MAX_PATH_LENGTH,
			)
			for filename in (
				"trial_history.json",
				"multifidelity_trial_history.json",
			)
		)
	for path, limit in paths:
		length = _windows_path_length(path)
		if length >= limit:
			raise ValueError(
				"MLflow FileStore path exceeds the supported Windows path limit "
				f"({length} >= {limit}): {path}"
			)


def _windows_safe_mlflow_keys(
	values: Mapping[str, Any],
	key_directory: Path | None,
	key_kind: str,
) -> tuple[dict[str, Any], dict[str, str]]:
	"""Shorten only MLflow key filenames that exceed Windows MAX_PATH."""
	if os.name != "nt" or key_directory is None:
		return dict(values), {}

	key_directory = key_directory.resolve()
	max_key_length = (
		WINDOWS_MAX_PATH_LENGTH - 1 - len(str(key_directory)) - 1
	)
	safe_values: dict[str, Any] = {}
	key_aliases: dict[str, str] = {}
	for key, value in values.items():
		if len(str(key_directory / key)) < WINDOWS_MAX_PATH_LENGTH:
			safe_values[key] = value
			continue
		hash_suffix = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
		prefix_length = max_key_length - len(hash_suffix) - 1
		if prefix_length < 1:
			raise ValueError(
				f"MLflow {key_kind} directory leaves no room for a Windows-safe key"
			)
		alias = (
			f"{key[:prefix_length].rstrip('._-')}_{hash_suffix}"
		)
		if (
			alias in values
			or alias in safe_values
			or alias in key_aliases
		):
			raise RuntimeError(f"MLflow {key_kind} key alias collision")
		safe_values[alias] = value
		key_aliases[alias] = key
	return safe_values, key_aliases


def _windows_safe_mlflow_parameters(
	parameters: Mapping[str, Any],
	params_directory: Path | None,
) -> tuple[dict[str, Any], dict[str, str]]:
	"""Shorten only parameter filenames that exceed Windows MAX_PATH."""
	return _windows_safe_mlflow_keys(parameters, params_directory, "parameter")


def _windows_safe_mlflow_metrics(
	metrics: Mapping[str, Any],
	metrics_directory: Path | None,
) -> tuple[dict[str, Any], dict[str, str]]:
	"""Shorten only metric filenames that exceed Windows MAX_PATH."""
	return _windows_safe_mlflow_keys(metrics, metrics_directory, "metric")


def _dataset_content_hash(dataset_source: str | None) -> str | None:
	"""Hash the raw bytes of the configured source dataset when available."""
	if dataset_source is None:
		return None
	return dataset_content_hash(dataset_source)


def _telemetry_payload(telemetry: Any) -> dict[str, Any]:
	"""Read the structured telemetry object without assuming a concrete caller type."""
	if is_dataclass(telemetry):
		return asdict(telemetry)
	if isinstance(telemetry, Mapping):
		return dict(telemetry)
	return {
		field: getattr(telemetry, field)
		for field in (
			"energy_wh",
			"energy_status",
			"energy_source",
			"energy_scope",
			"energy_method",
		)
		if hasattr(telemetry, field)
	}


def _run_energy_record(result: Mapping[str, Any]) -> dict[str, Any] | None:
	"""Validate and preserve run-level energy provenance independently of Pareto data."""
	telemetry = result.get("resource_telemetry")
	if telemetry is None:
		return None
	values = _telemetry_payload(telemetry)
	status = values.get("energy_status", "unavailable")
	if status not in {"measured", "calculated", "estimated", "unavailable"}:
		raise ValueError("Run-level telemetry energy status is invalid.")
	energy_wh = values.get("energy_wh")
	if energy_wh is not None and (
		isinstance(energy_wh, bool)
		or not isinstance(energy_wh, Real)
		or not math.isfinite(float(energy_wh))
		or energy_wh < 0
	):
		raise ValueError("Run-level telemetry energy must be finite and non-negative.")
	if status == "unavailable":
		if energy_wh is not None:
			raise ValueError("Unavailable run-level energy cannot include an energy value.")
		measurement_type = "unavailable"
	else:
		if energy_wh is None:
			raise ValueError("Available run-level energy must include an energy value.")
		measurement_type = "estimated" if status == "estimated" else "measured"
	return {
		"energy_wh": float(energy_wh) if energy_wh is not None else None,
		"energy_status": status,
		"energy_source": str(values.get("energy_source", "none")),
		"energy_scope": str(values.get("energy_scope", "unavailable")),
		"energy_method": str(values.get("energy_method", "unavailable")),
		"energy_measurement_type": measurement_type,
	}


def _dataset_filename(dataset_source: str | None) -> str | None:
	"""Return a source filename only; never persist its directory or URL."""
	if not dataset_source:
		return None
	parsed_source = urlparse(dataset_source)
	source_path = (
		parsed_source.path
		if parsed_source.scheme and len(parsed_source.scheme) > 1
		else dataset_source
	)
	return Path(source_path).name or None


def _package_versions() -> dict[str, str | None]:
	"""Return versions for the core libraries used by the research pipeline."""
	distributions = {
		"flaml": "FLAML",
		"mlflow": "mlflow",
		"numpy": "numpy",
		"optuna": "optuna",
		"pandas": "pandas",
		"scikit_learn": "scikit-learn",
	}
	versions: dict[str, str | None] = {}
	for key, distribution in distributions.items():
		try:
			versions[key] = version(distribution)
		except PackageNotFoundError:
			versions[key] = None
	return versions


def _candidate_energy_provenance(result: Mapping[str, Any]) -> list[dict[str, str]]:
	"""Collect unique candidate-stage provenance without duplicating trial history."""
	fields = (
		"energy_status",
		"energy_source",
		"energy_scope",
		"energy_method",
		"energy_measurement_type",
	)
	records: dict[str, dict[str, str]] = {}
	trials = result.get("optuna_trials", [])
	if not isinstance(trials, list):
		return []
	for trial in trials:
		if not isinstance(trial, Mapping):
			continue
		stages = trial.get("stage_history", [])
		if not isinstance(stages, list):
			continue
		for stage in stages:
			if not isinstance(stage, Mapping):
				continue
			provenance = {
				field: str(stage[field])
				for field in fields
				if stage.get(field) is not None
			}
			if provenance:
				records[json.dumps(provenance, sort_keys=True)] = provenance
	return [records[key] for key in sorted(records)]


def _selected_candidate_early_stopping(
	result: Mapping[str, Any],
) -> dict[str, Any]:
	"""Return the selected candidate's recorded high-fidelity fit configuration."""
	if not result.get("optuna_enabled"):
		return {"status": "not_applicable"}
	selected_trial_number = result.get("pareto_selected_trial")
	trials = result.get("optuna_trials", [])
	if isinstance(trials, list):
		for trial in trials:
			if (
				isinstance(trial, Mapping)
				and trial.get("trial_number") == selected_trial_number
			):
				stages = trial.get("stage_history", [])
				if isinstance(stages, list):
					for stage in stages:
						if (
							isinstance(stage, Mapping)
							and stage.get("fidelity") == "high"
							and isinstance(
								stage.get("estimator_early_stopping"),
								Mapping,
							)
						):
							return dict(stage["estimator_early_stopping"])
	return {"status": "unavailable"}


def _final_estimator_early_stopping(
	model: Any | None,
	result: Mapping[str, Any],
) -> dict[str, Any]:
	"""Capture early-stopping parameters from the fitted final estimator."""
	current = model
	visited: set[int] = set()
	while current is not None and id(current) not in visited:
		visited.add(id(current))
		child = next(
			(
				getattr(current, attribute, None)
				for attribute in ("estimator_", "estimator", "model")
				if getattr(current, attribute, None) is not current
			),
			None,
		)
		if child is None:
			break
		current = child
	parameters = estimator_early_stopping_parameters(current) if current else {}
	enabled = bool(
		parameters.get("early_stopping")
		or parameters.get("early_stopping_rounds") is not None
	)
	if result.get("final_model_source") == "optuna":
		fit_parameters: dict[str, Any] = {"enabled": False}
	else:
		fit_parameters = {"status": "not_exposed_by_flaml"}
	return {
		"enabled": enabled,
		"estimator_parameters": parameters,
		"fit_parameters": fit_parameters,
	}


def _run_manifest(
	*,
	dataset_name: str,
	dataset_source: str | None,
	target_column: str,
	training_data: Any | None,
	model: Any | None,
	result: Mapping[str, Any],
	experiment_id: str,
	mlflow_run_id: str,
	timestamp: str,
	random_seed: int,
	time_budget: int,
	mlflow_experiment_id: str | None = None,
	research_context: ResearchExecutionContext | None = None,
	end_to_end_elapsed_time_seconds: float | None = None,
) -> dict[str, Any]:
	"""Build the reproducibility record as an artifact in the existing MLflow run."""
	energy = _run_energy_record(result) or {
		"energy_wh": None,
		"energy_status": "unavailable",
		"energy_source": "none",
		"energy_scope": "unavailable",
		"energy_method": "unavailable",
		"energy_measurement_type": "unavailable",
	}
	pareto_report = result.get("pareto_analysis")
	pareto_methodology = (
		pareto_report.get("methodology", {})
		if isinstance(pareto_report, Mapping)
		else {}
	)
	if not isinstance(pareto_methodology, Mapping):
		pareto_methodology = {}
	candidate_energy = {
		field: result.get(f"pareto_selected_{field}")
		for field in (
			"energy_wh",
			"energy_status",
			"energy_source",
			"energy_scope",
			"energy_method",
			"energy_measurement_type",
			"fidelity",
		)
	}
	return {
		"schema_version": "1.0",
		"created_at": timestamp,
		"identity": {
			"experiment_id": experiment_id,
			"mlflow_run_id": mlflow_run_id,
			"mlflow_experiment_id": mlflow_experiment_id,
			"replicate_run_identity": experiment_id,
			"study_id": (
				research_context.study_id
				if research_context is not None
				else None
			),
			"condition_id": (
				research_context.condition_id
				if research_context is not None
				else None
			),
			"attempt_id": (
				research_context.attempt_id
				if research_context is not None
				else None
			),
			"method": (
				research_context.method
				if research_context is not None
				else None
			),
		},
		"data": {
			"dataset_name": dataset_name,
			"dataset_filename": _dataset_filename(dataset_source),
			"dataset_content_hash": _dataset_content_hash(dataset_source),
			"target_column": target_column,
			"task_type": result.get("task_type"),
			"requested_task_type": result.get(
				"requested_task_type",
				result.get("task_type"),
			),
			"resolved_task_type": result.get(
				"resolved_task_type",
				result.get("task_type"),
			),
			"row_count": (
				int(training_data.shape[0])
				if isinstance(training_data, pd.DataFrame)
				else None
			),
			"feature_count": (
				int(training_data.shape[1] - 1)
				if isinstance(training_data, pd.DataFrame)
				else None
			),
		},
		"split": {
			"random_seed": random_seed,
			"strategy": "80/10/10; classification stratified; regression unstratified",
			"data_split_id": result.get("data_split_id"),
			"train_samples": result.get("train_samples"),
			"validation_samples": result.get("validation_samples"),
			"test_samples": result.get("test_samples"),
		},
		"budget": {
			"requested_training_budget_seconds": time_budget,
			"mode": result.get(
				"training_mode",
				"contribution" if result.get("optuna_enabled") else "baseline",
			),
			"definition": result.get(
				"training_budget_definition",
				"Search and final refit; held-out evaluation is excluded.",
			),
			"flaml_allocation_seconds": result.get("flaml_time_budget"),
			"flaml_overrun_margin_seconds": result.get(
				"flaml_overrun_margin_seconds"
			),
			"final_refit_reserve_seconds": result.get(
				"final_training_reserve_seconds"
			),
			"candidate_search_reserve_seconds": result.get(
				"optuna_minimum_candidate_reserve_seconds"
			),
			"post_training_reserve_seconds": result.get(
				"post_training_reserve_seconds"
			),
			"training_compute_time_seconds": result.get("training_compute_time"),
			"held_out_evaluation_time_seconds": result.get(
				"held_out_evaluation_time"
			),
			"end_to_end_elapsed_time_seconds": end_to_end_elapsed_time_seconds,
			"end_to_end_elapsed_time_boundary": (
				"Wall-clock from AutoMLTrainer.run() entry through held-out "
				"evaluation, telemetry startup/finalization, report/history "
				"handling, and substantive MLflow logging including model/report "
				"artifacts; it includes telemetry checkpoint overhead and is distinct "
				"from the training-compute snapshot, which is captured before "
				"report/history persistence and MLflow finalization but includes "
				"held-out evaluation and synchronous telemetry overhead. Sampled "
				"immediately before research/run_manifest.json is written. Excludes "
				"manifest writing, the end-to-end metric write, trainer return, and "
				"runner durable-output writing."
			),
		},
		"optimizer": {
			"optuna_enabled": bool(result.get("optuna_enabled", False)),
			"flaml": {
				"metric": result.get("metric_used"),
				"random_seed": random_seed,
				"n_jobs": 1,
				"train_time_limit_seconds": result.get("flaml_trial_limit"),
			},
			"optuna": {
				"n_trials": result.get("optuna_n_trials", 0),
				"trial_limit": result.get("optuna_trial_limit", 0),
				"requested_trial_limit": result.get(
					"optuna_requested_trial_limit",
					0,
				),
				"stop_reason": result.get("optuna_stop_reason"),
				"min_remaining_seconds": result.get(
					"optuna_min_remaining_seconds"
				),
			},
			"fidelity_ladder": {
				level: fraction for level, fraction in FIDELITY_LEVELS
			},
			"promotion": {
				"strategy": FIDELITY_STRATEGY,
				"rule": FIDELITY_PROMOTION_RULE,
				"policy": PROMOTION_POLICY,
				"tolerance": PROMOTION_TOLERANCE,
				"minimum_history": PROMOTION_MIN_HISTORY,
			},
			"estimator_early_stopping": {
				"selected_candidate_high_fidelity": (
					_selected_candidate_early_stopping(result)
				),
				"final_estimator": _final_estimator_early_stopping(
					model,
					result,
				),
			},
		},
		"selection": {
			"selected_model": result.get("final_model_name"),
			"flaml_selected_model_family": result.get(
				"flaml_selected_model_family"
			),
			"selected_model_family": result.get("final_model_family"),
			"final_selection_method": result.get("final_selection_method"),
			"selected_optuna_trial": result.get("pareto_selected_trial"),
			"pareto_methodology_version": (
				pareto_report.get("schema_version")
				if isinstance(pareto_report, Mapping)
				else None
			),
			"pareto_tolerances": {
				"quality": pareto_methodology.get("quality_tolerance", 0.0),
				"energy": pareto_methodology.get("energy_tolerance", 0.0),
			},
		},
		"energy": {
			"run_level": energy,
			"candidate_level": {
				"selected_candidate": candidate_energy,
				"stage_provenance": _candidate_energy_provenance(result),
			},
			"flaml_aggregate": result.get("flaml_energy"),
		},
		"carbon": result.get("carbon"),
		"environment": {
			"python_version": sys.version.split()[0],
			"operating_system": {
				"system": platform.system(),
				"release": platform.release(),
				"architecture": platform.machine(),
			},
			"cpu_model": platform.processor() or None,
			"package_versions": _package_versions(),
		},
	}


@dataclass(frozen=True)
class MLflowConfig:
	"""MLflow settings read from the process environment."""

	tracking_uri: str
	experiment_name: str

	@classmethod
	def from_environment(cls) -> MLflowConfig:
		"""Return configured tracking settings, using local defaults."""
		return cls(
			tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "./mlruns"),
			experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", "BudgetAwareAutoML"),
		)


def log_mlflow_run(
	*,
	dataset_name: str,
	target_column: str,
	result: Mapping[str, Any],
	experiment_id: str,
	timestamp: str,
	random_seed: int,
	time_budget: int,
	training_data: Any | None = None,
	dataset_source: str | None = None,
	model: Any | None = None,
	end_to_end_started_at: float | None = None,
	deadline: float | None = None,
	artifacts: Sequence[Path] = (),
	research_context: ResearchExecutionContext | None = None,
) -> dict[str, Any] | None:
	"""Track a run using explicit study settings without leaking global URI state."""
	if research_context is not None:
		research_context.assert_active()
	try:
		import mlflow
	except Exception as error:
		LOGGER.warning(
			"MLflow tracking could not be initialized for experiment %s: %s",
			experiment_id,
			error,
			exc_info=True,
		)
		return None

	config = (
		MLflowConfig(
			tracking_uri=research_context.tracking_uri,
			experiment_name=research_context.experiment_name,
		)
		if research_context is not None
		else MLflowConfig.from_environment()
	)
	with _MLFLOW_TRACKING_LOCK:
		previous_tracking_uri = mlflow.get_tracking_uri()
		fluent = getattr(getattr(mlflow, "tracking", None), "fluent", None)
		active_experiment_marker = object()
		previous_active_experiment = getattr(
			fluent,
			"_active_experiment_id",
			active_experiment_marker,
		)
		try:
			mlflow.set_tracking_uri(_normalize_tracking_uri(config.tracking_uri))
			return _log_mlflow_run_impl(
				dataset_name=dataset_name,
				target_column=target_column,
				result=result,
				experiment_id=experiment_id,
				timestamp=timestamp,
				random_seed=random_seed,
				time_budget=time_budget,
				training_data=training_data,
				dataset_source=dataset_source,
				model=model,
				end_to_end_started_at=end_to_end_started_at,
				deadline=deadline,
				artifacts=artifacts,
				mlflow_config=config,
				research_context=research_context,
			)
		finally:
			if research_context is not None:
				try:
					mlflow.set_tracking_uri(previous_tracking_uri)
				finally:
					if previous_active_experiment is not active_experiment_marker:
						# MLflow has no public API to clear/restore an unset active experiment.
						fluent._active_experiment_id = previous_active_experiment


def _log_mlflow_run_impl(
	*,
	dataset_name: str,
	target_column: str,
	result: Mapping[str, Any],
	experiment_id: str,
	timestamp: str,
	random_seed: int,
	time_budget: int,
	training_data: Any | None = None,
	dataset_source: str | None = None,
	model: Any | None = None,
	end_to_end_started_at: float | None = None,
	deadline: float | None = None,
	artifacts: Sequence[Path] = (),
	mlflow_config: MLflowConfig,
	research_context: ResearchExecutionContext | None,
) -> dict[str, Any] | None:
	"""Track one successful training result without disrupting the training workflow."""
	try:
		import mlflow

		config = mlflow_config
		mlflow.set_tracking_uri(_normalize_tracking_uri(config.tracking_uri))
		if research_context is not None:
			_validate_windows_mlflow_paths(
				_local_tracking_path(config.tracking_uri),
				"0" * 18,
				dataset_input=training_data is not None,
				optuna_artifacts=(
					bool(result.get("optuna_enabled", False))
					and "optuna_status" in result
				),
			)
		experiment = mlflow.set_experiment(config.experiment_name)

		task_type = str(result["task_type"])
		metric_name = "accuracy" if task_type == "classification" else "r2"
		parameters = {
			"dataset_name": dataset_name,
			"target_column": target_column,
			"task_type": task_type,
			"requested_task_type": str(
				result.get("requested_task_type", task_type)
			),
			"resolved_task_type": str(
				result.get("resolved_task_type", task_type)
			),
			"best_model": str(result["best_model_name"]),
			"flaml_selected_model": str(result["best_model_name"]),
			"time_budget": time_budget,
			"random_seed": random_seed,
			"metric_used": str(result["metric_used"]),
			"preprocessing_fit_scope": str(
				result.get("preprocessing_fit_scope", PREPROCESSING_FIT_SCOPE)
			),
			"budget_status": str(result.get("budget_status", "unknown")),
			"budget_exceeded": bool(result.get("budget_exceeded", False)),
			"budget_exceeded_reason": str(
				result.get("budget_exceeded_reason") or ""
			),
			"optuna_budget_status": str(
				result.get("optuna_budget_status", "unknown")
			),
			"optuna_budget_exceeded": bool(
				result.get("optuna_budget_exceeded", False)
			),
			"optuna_budget_exceeded_reason": str(
				result.get("optuna_budget_exceeded_reason") or ""
			),
		}
		if result.get("final_selection_method") is not None:
			parameters["final_selection_method"] = str(
				result["final_selection_method"]
			)
		if result.get("final_selection_objectives") is not None:
			parameters["final_selection_objectives"] = json.dumps(
				_json_compatible(result["final_selection_objectives"]),
				sort_keys=True,
			)
		for field in (
			"pareto_candidate_count",
			"pareto_frontier_size",
			"pareto_excluded_candidate_count",
			"pareto_selected_trial",
			"pareto_selected_model_family",
			"pareto_selected_energy_status",
			"pareto_selected_energy_source",
			"pareto_selected_energy_scope",
			"pareto_selected_energy_method",
			"pareto_selected_energy_measurement_type",
			"pareto_selected_fidelity",
		):
			if result.get(field) is not None:
				parameters[field] = str(result[field])
		if result.get("pareto_exclusion_counts_by_reason") is not None:
			parameters["pareto_exclusion_counts_by_reason"] = json.dumps(
				_json_compatible(result["pareto_exclusion_counts_by_reason"]),
				sort_keys=True,
			)
		if result.get("pareto_selected_resource") is not None:
			parameters["pareto_selected_resource"] = json.dumps(
				_json_compatible(result["pareto_selected_resource"]),
				sort_keys=True,
			)
		if result.get("budget_exceeded_reason") is not None:
			parameters["budget_exceeded_reason"] = str(
				result["budget_exceeded_reason"]
			)
		if result.get("final_model_name") is not None:
			parameters["final_model_name"] = str(result["final_model_name"])
		if result.get("flaml_selected_model_family") is not None:
			parameters["flaml_selected_model_family"] = str(
				result["flaml_selected_model_family"]
			)
		parameters["final_model_source"] = str(
			result.get("final_model_source", "flaml")
		)
		if result.get("final_model_family") is not None:
			parameters["final_model_family"] = str(result["final_model_family"])
		if result.get("optuna_fallback_reason") is not None:
			parameters["optuna_fallback_reason"] = str(
				result["optuna_fallback_reason"]
			)
		final_model_params = result.get("final_model_params", {})
		if isinstance(final_model_params, Mapping):
			for name, value in final_model_params.items():
				parameters[f"final_model_param_{name}"] = (
					value if isinstance(value, str) else json.dumps(
						_json_compatible(value), sort_keys=True
					)
				)
		metrics = {
			metric_name: float(result["score"]),
			"search_time": float(result["search_time"]),
			"training_time": float(result["training_time"]),
			"training_compute_time": float(
				result.get("training_compute_time", result["training_time"])
			),
			"cpu_usage": float(result["cpu_usage"]),
			"ram_usage": float(result["ram_usage"]),
		}
		if result.get("validation_score") is not None:
			metrics["validation_score"] = float(result["validation_score"])
		if result.get("final_refit_validation_score") is not None:
			metrics["final_refit_validation_score"] = float(
				result["final_refit_validation_score"]
			)
		if result.get("test_score") is not None:
			metrics["test_score"] = float(result["test_score"])
		for key in (
			"flaml_selection_score",
			"final_training_time",
			"held_out_evaluation_time",
		):
			if result.get(key) is not None:
				metrics[key] = float(result[key])
		for scope, carbon_record in (
			result.get("carbon", {}).items()
			if isinstance(result.get("carbon"), Mapping)
			else ()
		):
			if not isinstance(carbon_record, Mapping):
				continue
			prefix = f"carbon_{scope}"
			for field in (
				"carbon_status",
				"carbon_unit",
				"carbon_intensity_value",
				"carbon_intensity_unit",
				"carbon_intensity_gco2e_per_kwh",
				"carbon_intensity_source",
				"carbon_intensity_region",
				"calculation_method",
				"energy_status",
				"energy_source",
				"energy_scope",
				"unavailable_reason",
			):
				value = carbon_record.get(field)
				if value is not None:
					parameters[f"{prefix}_{field}"] = str(value)
			value = carbon_record.get("carbon_gco2e")
			if value is not None:
				if (
					isinstance(value, bool)
					or not isinstance(value, Real)
					or not math.isfinite(float(value))
					or value < 0
				):
					raise ValueError(
						f"Carbon emissions for {scope} must be finite and non-negative."
					)
				metrics[f"{prefix}_gco2e"] = float(value)
		run_energy = _run_energy_record(result)
		if run_energy is not None:
			for field in (
				"energy_wh",
				"energy_status",
				"energy_source",
				"energy_scope",
				"energy_method",
				"energy_measurement_type",
			):
				parameters[f"resource_telemetry_{field}"] = str(
					run_energy[field]
					if run_energy[field] is not None
					else ""
				)
			if run_energy["energy_wh"] is not None:
				metrics["resource_telemetry_energy_wh"] = float(
					run_energy["energy_wh"]
				)
		final_refit_energy = result.get("final_refit_energy")
		if isinstance(final_refit_energy, Mapping):
			for field in (
				"energy_status",
				"energy_source",
				"energy_scope",
				"energy_method",
				"measurement_level",
			):
				if final_refit_energy.get(field) is not None:
					parameters[f"final_refit_{field}"] = str(
						final_refit_energy[field]
					)
			energy_wh = final_refit_energy.get("energy_wh")
			if energy_wh is not None:
				if (
					isinstance(energy_wh, bool)
					or not isinstance(energy_wh, Real)
					or not math.isfinite(float(energy_wh))
					or energy_wh < 0
				):
					raise ValueError(
						"Final-refit energy must be finite and non-negative."
					)
				metrics["final_refit_energy_wh"] = float(energy_wh)
		for key in (
			"pareto_candidate_count",
			"pareto_frontier_size",
			"pareto_excluded_candidate_count",
			"pareto_selected_validation_score",
			"pareto_selected_energy_wh",
		):
			if result.get(key) is not None:
				metrics[key] = float(result[key])
		optuna_enabled = bool(result.get("optuna_enabled", False))
		if "optuna_status" in result:
			fidelity_trials = result.get("optuna_trials", [])
			if not isinstance(fidelity_trials, list):
				fidelity_trials = []
			fidelity_enabled = optuna_enabled and result.get("optuna_status") not in {
				"disabled_by_configuration",
				"unsupported_model",
			}
			multifidelity_summary = _summarize_multifidelity_trials(
				fidelity_trials
			)
			parameters.update(
				{
					"optuna_enabled": optuna_enabled,
					"optuna_status": str(result["optuna_status"]),
					"optuna_n_trials": int(result.get("optuna_n_trials", 0)),
					"optuna_trial_limit": int(
						result.get("optuna_trial_limit", 0)
					),
					"optuna_requested_trial_limit": int(
						result.get("optuna_requested_trial_limit", 0)
					),
					"optuna_stop_reason": str(
						result.get("optuna_stop_reason", "unknown")
					),
					"optuna_completed_trials": int(
						result.get("optuna_completed_trials", 0)
					),
					"optuna_pruned_trials": int(result.get("optuna_pruned_trials", 0)),
					"optuna_failed_trials": int(result.get("optuna_failed_trials", 0)),
					"multi_fidelity_enabled": fidelity_enabled,
					"fidelity_strategy": FIDELITY_STRATEGY,
					"fidelity_levels": json.dumps(
						{level: fraction for level, fraction in FIDELITY_LEVELS},
						sort_keys=True,
					),
					"fidelity_resource_parameters": json.dumps(
						TRAINING_RESOURCE_PARAMETERS,
						sort_keys=True,
					),
					"promotion_rule": FIDELITY_PROMOTION_RULE,
					"promotion_policy": PROMOTION_POLICY,
					"promotion_tolerance": float(PROMOTION_TOLERANCE),
					"minimum_comparison_count": int(PROMOTION_MIN_HISTORY),
				}
			)
			if result.get("optuna_model_family") is not None:
				parameters["optuna_model_family"] = str(result["optuna_model_family"])
			if result.get("optuna_model_name") is not None:
				parameters["optuna_model_name"] = str(result["optuna_model_name"])
			if result.get("optuna_best_trial") is not None:
				parameters["optuna_best_trial"] = int(result["optuna_best_trial"])
			if result.get("optuna_best_score") is not None:
				metrics["optuna_best_score"] = float(result["optuna_best_score"])
			metrics["optuna_time"] = float(result.get("optuna_time", 0.0))
			metrics["optuna_trial_count"] = float(result.get("optuna_n_trials", 0))
			metrics["optuna_n_trials"] = float(result.get("optuna_n_trials", 0))
			metrics["optuna_completed_trials"] = float(
				result.get("optuna_completed_trials", 0)
			)
			metrics["optuna_pruned_trials"] = float(
				result.get("optuna_pruned_trials", 0)
			)
			metrics["optuna_failed_trials"] = float(
				result.get("optuna_failed_trials", 0)
			)
			metrics["multifidelity_trial_count"] = float(len(fidelity_trials))
			metrics["multifidelity_completed_trials"] = float(
				sum(trial.get("status") == "completed" for trial in fidelity_trials)
			)
			metrics["multifidelity_budget_limited_trials"] = float(
				sum(
					trial.get("status") == "budget_limited"
					for trial in fidelity_trials
				)
			)
			for fidelity in ("low", "medium", "high"):
				metrics[f"multifidelity_{fidelity}_evaluations"] = float(
					sum(
						fidelity in trial.get("validation_scores", {})
						for trial in fidelity_trials
					)
				)
			metrics.update(
				{
					name: value
					for name, value in multifidelity_summary.items()
					if value is not None
				}
			)
			best_params = result.get("optuna_best_params", {})
			if isinstance(best_params, Mapping):
				for name, value in best_params.items():
					parameters[f"optuna_best_param_{name}"] = (
						value if isinstance(value, str) else json.dumps(
							_json_compatible(value), sort_keys=True
						)
					)
		tracking_path = _local_tracking_path(config.tracking_uri)
		_validate_windows_mlflow_paths(
			tracking_path,
			str(experiment.experiment_id),
			dataset_input=training_data is not None,
			optuna_artifacts=(
				optuna_enabled and "optuna_status" in result
			),
		)
		tags = {
			"project": "BudgetAwareAutoML",
			"task_type": task_type,
			"dataset_name": dataset_name,
			"target_column": target_column,
			"best_model": str(result["best_model_name"]),
			"experiment_id": experiment_id,
			"timestamp": timestamp,
		}
		if research_context is not None:
			dataset_hash = result.get("dataset_hash") or _dataset_content_hash(
				dataset_source
			)
			parameters.update(
				{
					"study_id": research_context.study_id,
					"condition_id": research_context.condition_id,
					"attempt_id": research_context.attempt_id,
					"research_method": research_context.method,
					"dataset_identity": str(dataset_hash or ""),
				}
			)
			tags.update(
				{
					"study_id": research_context.study_id,
					"condition_id": research_context.condition_id,
					"attempt_id": research_context.attempt_id,
					"method": research_context.method,
					"dataset_identity": str(dataset_hash or ""),
					"seed": str(random_seed),
					"budget_seconds": str(time_budget),
					"mlflow_experiment_id": str(experiment.experiment_id),
				}
			)

		def optional_work_has_time() -> bool:
			return (
				deadline is None
				or deadline - time.monotonic()
				> OPTIONAL_ARTIFACT_RESERVE_SECONDS
			)

		with mlflow.start_run(run_name=f"{dataset_name}-{experiment_id}") as run:
			params_directory = (
				tracking_path
				/ str(experiment.experiment_id)
				/ str(run.info.run_id)
				/ "params"
				if tracking_path is not None
				else None
			)
			metrics_directory = (
				tracking_path
				/ str(experiment.experiment_id)
				/ str(run.info.run_id)
				/ "metrics"
				if tracking_path is not None
				else None
			)
			mlflow_parameters, parameter_key_aliases = (
				_windows_safe_mlflow_parameters(parameters, params_directory)
			)
			mlflow_metrics, metric_key_aliases = _windows_safe_mlflow_metrics(
				metrics,
				metrics_directory,
			)
			mlflow.log_params(mlflow_parameters)
			if parameter_key_aliases:
				mlflow.log_dict(
					parameter_key_aliases,
					"research/parameter_key_map.json",
				)
			if metric_key_aliases:
				mlflow.log_dict(
					metric_key_aliases,
					"research/metric_key_map.json",
				)
			mlflow.log_metrics(mlflow_metrics)
			mlflow.set_tags(tags)
			if research_context is not None:
				mlflow.set_tag("mlflow_run_id", str(run.info.run_id))
			research_manifest_status = "failed"
			if training_data is not None and optional_work_has_time():
				try:
					dataset = mlflow.data.from_pandas(
						training_data,
						source=dataset_source,
						targets=target_column,
						name=dataset_name,
					)
					mlflow.log_input(dataset, context="training")
				except Exception as error:
					LOGGER.warning(
						"MLflow could not log the dataset for experiment %s; "
						"the remaining run metadata will still be tracked: %s",
						experiment_id,
						error,
						exc_info=True,
					)

			for artifact in artifacts:
				if artifact.is_file() and optional_work_has_time():
					mlflow.log_artifact(str(artifact), artifact_path="reports")

			if (
				optuna_enabled
				and "optuna_status" in result
				and optional_work_has_time()
			):
				try:
					mlflow.log_dict(
						_json_compatible(result.get("optuna_trials", [])),
						"optuna/trial_history.json",
					)
					mlflow.log_dict(
						_json_compatible(result.get("optuna_trials", [])),
						"optuna/multifidelity_trial_history.json",
					)
					mlflow.log_dict(
						_json_compatible(result.get("optuna_best_params", {})),
						"optuna/best_parameters.json",
					)
					mlflow.log_dict(
						{
							"status": result.get("optuna_status"),
							"n_trials": result.get("optuna_n_trials", 0),
							"trial_limit": result.get("optuna_trial_limit", 0),
							"requested_trial_limit": result.get(
								"optuna_requested_trial_limit",
								0,
							),
							"stop_reason": result.get("optuna_stop_reason"),
							"completed_trials": result.get(
								"optuna_completed_trials", 0
							),
							"pruned_trials": result.get("optuna_pruned_trials", 0),
							"failed_trials": result.get("optuna_failed_trials", 0),
							"best_score": result.get("optuna_best_score"),
							"best_trial": result.get("optuna_best_trial"),
							"best_parameters": _json_compatible(
								result.get("optuna_best_params", {})
							),
							"optimization_time": result.get("optuna_time", 0.0),
							"multi_fidelity_enabled": fidelity_enabled,
							"fidelity_strategy": FIDELITY_STRATEGY,
							"fidelity_levels": {
								level: fraction
								for level, fraction in FIDELITY_LEVELS
							},
							"resource_parameters": TRAINING_RESOURCE_PARAMETERS,
							"promotion_rule": FIDELITY_PROMOTION_RULE,
							"promotion_policy": PROMOTION_POLICY,
							"promotion_tolerance": float(PROMOTION_TOLERANCE),
							"minimum_comparison_count": int(PROMOTION_MIN_HISTORY),
							"multi_fidelity_summary": multifidelity_summary,
							"budget_status": result.get("budget_status", "unknown"),
							"budget_exceeded": result.get("budget_exceeded", False),
							"budget_exceeded_reason": result.get(
								"budget_exceeded_reason"
							),
							"optuna_budget_status": result.get(
								"optuna_budget_status",
								"unknown",
							),
							"optuna_budget_exceeded": result.get(
								"optuna_budget_exceeded",
								False,
							),
							"optuna_budget_exceeded_reason": result.get(
								"optuna_budget_exceeded_reason"
							),
							"fallback_reason": result.get(
								"optuna_fallback_reason"
							),
						},
						"optuna/summary.json",
					)
				except Exception as error:
					LOGGER.warning(
						"MLflow could not log Optuna artifacts for experiment %s: %s",
						experiment_id,
						error,
						exc_info=True,
					)
					if research_context is not None:
						raise

			pareto_analysis = result.get("pareto_analysis")
			if (
				isinstance(pareto_analysis, Mapping)
				and optional_work_has_time()
			):
				try:
					mlflow.log_dict(
						_json_compatible(pareto_analysis),
						"pareto/analysis.json",
					)
				except Exception as error:
					LOGGER.warning(
						"MLflow could not log Pareto analysis for experiment %s: %s",
						experiment_id,
						error,
						exc_info=True,
					)
					if research_context is not None:
						raise

			if "final_model_name" in result and optional_work_has_time():
				try:
					mlflow.log_dict(
						{
							"flaml_selected_model": result["best_model_name"],
							"flaml_selected_model_family": result.get(
								"flaml_selected_model_family"
							),
							"final_model_family": result.get("final_model_family"),
							"final_model_name": result["final_model_name"],
							"final_model_source": result.get(
								"final_model_source", "flaml"
							),
							"flaml_validation_score": result.get(
								"flaml_selection_score"
							),
							"final_refit_validation_score": result.get(
								"final_refit_validation_score"
							),
							"optuna_validation_score": result.get(
								"optuna_best_score"
							),
							"final_model_params": _json_compatible(final_model_params),
							"final_selection_method": result.get(
								"final_selection_method",
								"flaml",
							),
							"final_selection_objectives": _json_compatible(
								result.get("final_selection_objectives", [])
							),
							"pareto_frontier_size": result.get(
								"pareto_frontier_size"
							),
							"pareto_candidate_count": result.get(
								"pareto_candidate_count"
							),
							"pareto_excluded_candidate_count": result.get(
								"pareto_excluded_candidate_count"
							),
							"pareto_selected_trial": result.get(
								"pareto_selected_trial"
							),
							"pareto_selected_model_family": result.get(
								"pareto_selected_model_family"
							),
							"pareto_selected_validation_score": result.get(
								"pareto_selected_validation_score"
							),
							"pareto_selected_energy_wh": result.get(
								"pareto_selected_energy_wh"
							),
							"pareto_selected_energy_status": result.get(
								"pareto_selected_energy_status"
							),
							"pareto_selected_energy_source": result.get(
								"pareto_selected_energy_source"
							),
							"pareto_selected_energy_scope": result.get(
								"pareto_selected_energy_scope"
							),
							"pareto_selected_energy_method": result.get(
								"pareto_selected_energy_method"
							),
							"pareto_selected_fidelity": result.get(
								"pareto_selected_fidelity"
							),
							"pareto_selected_resource": _json_compatible(
								result.get("pareto_selected_resource", {})
							),
						},
						"model/final_model_metadata.json",
					)
				except Exception as error:
					LOGGER.warning(
						"MLflow could not log final model metadata for experiment %s: %s",
						experiment_id,
						error,
						exc_info=True,
					)
					if research_context is not None:
						raise

			model_artifact_status = "not_requested"
			if model is not None and (
				deadline is None
				or deadline - time.monotonic()
				> OPTIONAL_MODEL_ARTIFACT_RESERVE_SECONDS
			):
				try:
					from mlflow import sklearn as mlflow_sklearn

					mlflow_sklearn.log_model(model, artifact_path="model")
					model_artifact_status = "logged"
				except Exception as error:
					model_artifact_status = "failed"
					LOGGER.warning(
						"MLflow could not serialize the model for experiment %s; "
						"report artifacts were logged instead: %s",
						experiment_id,
						error,
						exc_info=True,
					)
					if research_context is not None:
						raise
			elif model is not None:
				model_artifact_status = "skipped_budget_reserve"
				LOGGER.info(
					"Skipping optional MLflow model artifact for experiment %s "
					"to preserve the global training deadline.",
					experiment_id,
				)

			end_to_end_elapsed_time: float | None = None
			try:
				manifest = _run_manifest(
					dataset_name=dataset_name,
					dataset_source=dataset_source,
					target_column=target_column,
					training_data=training_data,
					model=model,
					result=result,
					experiment_id=experiment_id,
					mlflow_run_id=str(run.info.run_id),
					timestamp=timestamp,
					random_seed=random_seed,
					time_budget=time_budget,
					mlflow_experiment_id=str(experiment.experiment_id),
					research_context=research_context,
				)
				if end_to_end_started_at is not None:
					end_to_end_elapsed_time = (
						time.monotonic() - end_to_end_started_at
					)
					manifest["budget"][
						"end_to_end_elapsed_time_seconds"
					] = end_to_end_elapsed_time
				mlflow.log_dict(
					_json_compatible(manifest),
					RESEARCH_MANIFEST_ARTIFACT_PATH,
				)
				research_manifest_status = "logged"
			except Exception as error:
				LOGGER.warning(
					"MLflow could not log the research run manifest for experiment %s: %s",
					experiment_id,
					error,
					exc_info=True,
				)
				raise

			if end_to_end_elapsed_time is not None:
				try:
					mlflow.log_metric(
						"end_to_end_elapsed_time",
						end_to_end_elapsed_time,
					)
				except Exception as error:
					LOGGER.warning(
						"MLflow could not log end-to-end timing for experiment %s: %s",
						experiment_id,
						error,
						exc_info=True,
					)
					if research_context is not None:
						raise
			return {
				"experiment_name": config.experiment_name,
				"experiment_id": str(experiment.experiment_id),
				"run_id": str(run.info.run_id),
				"research_manifest_status": research_manifest_status,
				"research_manifest_artifact_path": (
					RESEARCH_MANIFEST_ARTIFACT_PATH
				),
				"model_artifact_status": model_artifact_status,
				"end_to_end_elapsed_time": end_to_end_elapsed_time,
			}
	except Exception as error:
		LOGGER.warning(
			"MLflow tracking failed for experiment %s; training results remain available "
			"in the existing experiment history: %s",
			experiment_id,
			error,
			exc_info=True,
		)
		return None
