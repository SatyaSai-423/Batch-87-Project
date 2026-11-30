"""Sequential orchestration for explicitly configured research conditions."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import uuid
from typing import Any, Literal

from automl.data_loader import DataLoader
from automl.dataset_identity import dataset_content_hash
from automl.research_context import (
	ResearchExecutionContext,
	_activate_research_context,
	_deactivate_research_context,
	validate_research_identifier,
)
from automl.trainer import AutoMLTrainer


RunMode = Literal["baseline", "contribution"]
_MODE_ORDER: dict[str, int] = {"baseline": 0, "contribution": 1}
_MAX_RANDOM_SEED = 2**32 - 1
OUTPUT_SCHEMA_VERSION = "1.0"
RESEARCH_OUTPUT_ROOT = Path(__file__).resolve().parents[2] / "research_runs"
_SECRET_KEY = re.compile(
	r"(password|passwd|secret|api[_-]?key|token|credential)",
	re.IGNORECASE,
)
_SECRET_ASSIGNMENT = re.compile(
	r"(?i)\b(password|passwd|secret|api[_-]?key|token|credential)"
	r"(\s*[:=]\s*)([^\s,;]+)"
)
_WINDOWS_PATH = re.compile(r"(?i)\b[A-Z]:\\(?:[^\\\s\"']+\\)*[^\\\s\"']*")
_HOME_PATH = re.compile(r"(?<![\w.])/(?:home|Users)/[^/\s\"']+(?:/[^/\s\"']*)*")
_ACTIVE_STUDY_PATHS: set[Path] = set()
_ACTIVE_STUDY_IDS: set[str] = set()
_ACTIVE_STUDY_PATHS_LOCK = threading.Lock()


@dataclass(frozen=True)
class ResearchDataset:
	"""Dataset and target configuration for a research condition matrix."""

	dataset_path: Path
	target_column: str
	dataset_name: str | None = None

	def __post_init__(self) -> None:
		path = Path(self.dataset_path)
		if not str(path).strip():
			raise ValueError("dataset_path must be provided")
		if not path.exists() or not path.is_file():
			raise ValueError(f"Dataset file does not exist: {path}")
		if path.suffix.lower() != ".csv":
			raise ValueError("Research datasets must be CSV files")
		if not isinstance(self.target_column, str) or not self.target_column.strip():
			raise ValueError("target_column must be provided")
		if self.dataset_name is not None and (
			not isinstance(self.dataset_name, str) or not self.dataset_name.strip()
		):
			raise ValueError("dataset_name must be a non-empty string when provided")
		object.__setattr__(self, "dataset_path", path)
		if self.dataset_name is None:
			object.__setattr__(self, "dataset_name", path.stem)


@dataclass(frozen=True)
class ExperimentCondition:
	"""One fully specified baseline or contribution run."""

	study_id: str
	condition_id: str
	dataset_path: Path
	dataset_name: str
	target_column: str
	mode: RunMode
	seed: int
	time_budget: int
	replicate_id: str

	def __post_init__(self) -> None:
		validate_research_identifier(self.study_id, "study_id")
		validate_research_identifier(self.condition_id, "condition_id")
		if not isinstance(self.replicate_id, str) or not self.replicate_id.strip():
			raise ValueError("replicate_id must be provided")
		dataset = ResearchDataset(
			dataset_path=self.dataset_path,
			dataset_name=self.dataset_name,
			target_column=self.target_column,
		)
		object.__setattr__(self, "dataset_path", dataset.dataset_path)
		if not isinstance(self.mode, str) or self.mode not in _MODE_ORDER:
			raise ValueError("mode must be 'baseline' or 'contribution'")
		if (
			isinstance(self.seed, bool)
			or not isinstance(self.seed, int)
			or not 0 <= self.seed <= _MAX_RANDOM_SEED
		):
			raise ValueError(f"seed must be an integer from 0 to {_MAX_RANDOM_SEED}")
		if (
			isinstance(self.time_budget, bool)
			or not isinstance(self.time_budget, int)
			or self.time_budget <= 0
		):
			raise ValueError("time_budget must be a positive integer")


@dataclass(frozen=True)
class ExperimentAttempt:
	"""Outcome of one runner condition without synthetic failure metrics."""

	condition: ExperimentCondition
	status: Literal["success", "failure"]
	trainer_result: dict[str, Any] | None = None
	failure_type: str | None = None
	failure_reason: str | None = None
	execution_order: int = 1
	dataset_content_hash: str | None = None
	dataset_task_type: str | None = None
	output_schema_version: str = OUTPUT_SCHEMA_VERSION
	failure_diagnostic: dict[str, Any] | None = None
	attempt_id: str | None = None

	def __post_init__(self) -> None:
		if (
			isinstance(self.execution_order, bool)
			or not isinstance(self.execution_order, int)
			or self.execution_order < 1
		):
			raise ValueError("execution_order must be a positive integer")
		if self.output_schema_version != OUTPUT_SCHEMA_VERSION:
			raise ValueError("Unsupported output schema version")
		if self.dataset_content_hash is not None and not re.fullmatch(
			r"sha256:[0-9a-f]{64}",
			self.dataset_content_hash,
		):
			raise ValueError("dataset_content_hash must be a SHA-256 identity")
		if self.status == "success":
			if self.trainer_result is None or self.failure_type or self.failure_reason:
				raise ValueError("A successful attempt requires only a trainer result")
		elif self.status == "failure":
			if self.trainer_result is not None or not self.failure_type or not self.failure_reason:
				raise ValueError("A failed attempt requires a failure type and reason")
		else:
			raise ValueError("status must be 'success' or 'failure'")


def _validated_values(
	name: str,
	values: Iterable[Any],
) -> tuple[Any, ...]:
	result = tuple(values)
	if not result:
		raise ValueError(f"At least one {name} must be provided")
	return result


def expand_conditions(
	*,
	study_id: str,
	datasets: Iterable[ResearchDataset],
	modes: Iterable[str],
	seeds: Iterable[int],
	time_budgets: Iterable[int],
	replicate_ids: Iterable[str],
) -> tuple[ExperimentCondition, ...]:
	"""Expand a condition matrix in a stable order independent of input order."""
	if not isinstance(study_id, str) or not study_id.strip():
		raise ValueError("study_id must be provided")
	validate_research_identifier(study_id, "study_id")
	dataset_values = _validated_values("dataset", datasets)
	if any(not isinstance(dataset, ResearchDataset) for dataset in dataset_values):
		raise TypeError("datasets must contain ResearchDataset values")
	mode_values = _validated_values("mode", modes)
	if any(
		not isinstance(mode, str) or mode not in _MODE_ORDER
		for mode in mode_values
	):
		raise ValueError("modes may contain only 'baseline' and 'contribution'")
	if len(set(mode_values)) != len(mode_values):
		raise ValueError("modes must not contain duplicates")
	seed_values = _validated_values("seed", seeds)
	for seed in seed_values:
		if (
			isinstance(seed, bool)
			or not isinstance(seed, int)
			or not 0 <= seed <= _MAX_RANDOM_SEED
		):
			raise ValueError(
				f"seeds must be integers from 0 to {_MAX_RANDOM_SEED}"
			)
	budget_values = _validated_values("time budget", time_budgets)
	for budget in budget_values:
		if (
			isinstance(budget, bool)
			or not isinstance(budget, int)
			or budget <= 0
		):
			raise ValueError("time_budgets must be positive integers")
	replicate_values = _validated_values("replicate identity", replicate_ids)
	if any(
		not isinstance(replicate, str) or not replicate.strip()
		for replicate in replicate_values
	):
		raise ValueError("replicate_ids must be non-empty strings")
	if len(set(seed_values)) != len(seed_values):
		raise ValueError("seeds must not contain duplicates")
	if len(set(budget_values)) != len(budget_values):
		raise ValueError("time_budgets must not contain duplicates")
	if len(set(replicate_values)) != len(replicate_values):
		raise ValueError("replicate_ids must not contain duplicates")

	ordered_datasets = sorted(
		dataset_values,
		key=lambda item: (
			str(item.dataset_name).casefold(),
			str(item.dataset_path.resolve()).casefold(),
			item.target_column.casefold(),
		),
	)
	if len(
		{
			(
				dataset.dataset_path.resolve(),
				dataset.dataset_name,
				dataset.target_column,
			)
			for dataset in ordered_datasets
		}
	) != len(ordered_datasets):
		raise ValueError("datasets must not contain duplicates")

	conditions: list[ExperimentCondition] = []
	for dataset in ordered_datasets:
		for mode in sorted(mode_values, key=_MODE_ORDER.__getitem__):
			for seed in sorted(seed_values):
				for budget in sorted(budget_values):
					for replicate_id in sorted(replicate_values):
						condition_id = f"condition-{len(conditions) + 1:06d}"
						conditions.append(
							ExperimentCondition(
								study_id=study_id,
								condition_id=condition_id,
								dataset_path=dataset.dataset_path,
								dataset_name=str(dataset.dataset_name),
								target_column=dataset.target_column,
								mode=mode,  # validated against RunMode above
								seed=seed,
								time_budget=budget,
								replicate_id=replicate_id,
							)
						)
	return tuple(conditions)


def _failure_attempt(
	condition: ExperimentCondition,
	error: Exception,
	*,
	execution_order: int = 1,
	dataset_content_hash: str | None = None,
	dataset_task_type: str | None = None,
	failure_diagnostic: dict[str, Any] | None = None,
	attempt_id: str | None = None,
) -> ExperimentAttempt:
	if failure_diagnostic is not None:
		failure_diagnostic = {
			**failure_diagnostic,
			"diagnostic_type": "FAILURE DIAGNOSTIC",
			"dataset_content_hash": dataset_content_hash,
			"task_type": dataset_task_type,
		}
	return ExperimentAttempt(
		condition=condition,
		status="failure",
		failure_type=type(error).__name__,
		failure_reason=str(error) or type(error).__name__,
		execution_order=execution_order,
		dataset_content_hash=dataset_content_hash,
		dataset_task_type=dataset_task_type,
		failure_diagnostic=failure_diagnostic,
		attempt_id=attempt_id,
	)


def _execute_loaded_condition(
	condition: ExperimentCondition,
	data: Any,
	*,
	trainer_factory: Callable[..., Any] | None,
	execution_order: int,
	dataset_content_hash: str | None,
	dataset_task_type: str | None,
	research_context: ResearchExecutionContext,
) -> ExperimentAttempt:
	if not isinstance(research_context, ResearchExecutionContext):
		raise TypeError("research_context must be a ResearchExecutionContext")
	trainer_type = trainer_factory if trainer_factory is not None else AutoMLTrainer
	trainer: Any | None = None
	try:
		trainer_kwargs = {
			"target_column": condition.target_column,
			"dataset_name": condition.dataset_name,
			"time_budget": condition.time_budget,
			"dataset_source": str(condition.dataset_path),
			"random_seed": condition.seed,
			"research_context": research_context,
			"algorithm_mode": (
				"baseline"
				if condition.mode == "baseline"
				else "proposed"
			),
		}
		trainer = trainer_type(
			data,
			**trainer_kwargs,
		)
		result = trainer.run()
	except Exception as error:
		return _failure_attempt(
			condition,
			error,
			execution_order=execution_order,
			dataset_content_hash=dataset_content_hash,
			dataset_task_type=dataset_task_type,
			failure_diagnostic=getattr(
				trainer,
				"failure_diagnostic",
				None,
			),
			attempt_id=research_context.attempt_id,
		)
	if not isinstance(result, dict):
		return _failure_attempt(
			condition,
			TypeError("The trainer must return a dictionary result"),
			execution_order=execution_order,
			dataset_content_hash=dataset_content_hash,
			dataset_task_type=dataset_task_type,
			attempt_id=research_context.attempt_id,
		)
	return ExperimentAttempt(
		condition=condition,
		status="success",
		trainer_result=result,
		execution_order=execution_order,
		dataset_content_hash=dataset_content_hash,
		dataset_task_type=dataset_task_type,
		attempt_id=research_context.attempt_id,
	)


def run_condition(
	condition: ExperimentCondition,
	*,
	output_dir: str | Path,
	trainer_factory: Callable[..., Any] | None = None,
	loader_factory: Callable[..., Any] | None = None,
) -> ExperimentAttempt:
	"""Run one condition through the reserved and journaled research workflow."""
	if not isinstance(condition, ExperimentCondition):
		raise TypeError("condition must be an ExperimentCondition")
	attempts = run_conditions(
		(condition,),
		output_dir=output_dir,
		trainer_factory=trainer_factory,
		loader_factory=loader_factory,
	)
	if len(attempts) != 1:
		raise RuntimeError(
			"run_condition did not produce exactly one new condition attempt"
		)
	return attempts[0]


def run_conditions(
	conditions: Sequence[ExperimentCondition],
	*,
	output_dir: str | Path,
	trainer_factory: Callable[..., Any] | None = None,
	loader_factory: Callable[..., Any] | None = None,
	resume: bool = False,
) -> tuple[ExperimentAttempt, ...]:
	"""Execute conditions sequentially, preserving their supplied order."""
	if not conditions:
		raise ValueError("At least one experiment condition must be provided")
	if any(not isinstance(condition, ExperimentCondition) for condition in conditions):
		raise TypeError("conditions must contain ExperimentCondition values")
	if len({condition.study_id for condition in conditions}) != 1:
		raise ValueError("All conditions in a batch must share one study_id")
	if len({condition.condition_id for condition in conditions}) != len(conditions):
		raise ValueError("condition_id values must be unique within a batch")
	with ResearchStudyReservation(
		output_dir,
		study_id=conditions[0].study_id,
		resume=resume,
	) as reservation:
		study_dir = reservation.output_dir
		_initialize_study(study_dir, conditions, resume=resume)
		journal = _AttemptJournal(study_dir, conditions)
		attempts = _run_conditions_persisted(
			conditions,
			trainer_factory=trainer_factory,
			loader_factory=loader_factory,
			study_dir=study_dir,
			journal=journal,
			reservation=reservation,
		)
		_finalize_study(study_dir, conditions, journal.records)
		return attempts


def _run_conditions_persisted(
	conditions: Sequence[ExperimentCondition],
	*,
	trainer_factory: Callable[..., Any] | None,
	loader_factory: Callable[..., Any] | None,
	study_dir: Path,
	journal: _AttemptJournal,
	reservation: ResearchStudyReservation,
) -> tuple[ExperimentAttempt, ...]:
	"""Preflight all datasets, then durably execute non-completed conditions."""
	loader_type = loader_factory if loader_factory is not None else DataLoader
	prepared: list[
		tuple[ExperimentCondition, Any, Exception | None, str | None, str | None]
	] = []
	for condition in conditions:
		dataset_hash: str | None = None
		try:
			dataset_hash = dataset_content_hash(condition.dataset_path)
			data = loader_type(condition.dataset_path).load_data()
		except Exception as error:
			prepared.append((condition, None, error, dataset_hash, None))
			continue
		if condition.target_column not in data.columns:
			raise ValueError(
				f"Target column not found in dataset: {condition.target_column}"
			)
		try:
			task_type = AutoMLTrainer._detect_task_type(data[condition.target_column])
		except ValueError:
			task_type = None
		prepared.append((condition, data, None, dataset_hash, task_type))

	previous_hashes = {
		str(record.get("condition_id")): record.get("dataset_content_hash")
		for record in journal.records
		if record.get("dataset_content_hash") is not None
	}
	for condition, _, _, dataset_hash, _ in prepared:
		previous_hash = previous_hashes.get(condition.condition_id)
		if (
			previous_hash is not None
			and dataset_hash is not None
			and dataset_hash != previous_hash
		):
			raise ValueError(
				"Dataset content changed since the research study was started"
			)

	attempts: list[ExperimentAttempt] = []
	for execution_order, (
		condition,
		data,
		load_error,
		dataset_hash,
		task_type,
	) in enumerate(prepared, start=1):
		if journal.has_completed_attempt(condition.condition_id):
			continue
		attempt_id = uuid.uuid4().hex
		attempt_dir = (
			study_dir
			/ "conditions"
			/ condition.condition_id
			/ "attempts"
			/ attempt_id
		)
		journal_record = journal.begin(
			condition,
			attempt_id=attempt_id,
			execution_order=execution_order,
			dataset_hash=dataset_hash,
			task_type=task_type,
			attempt_dir=attempt_dir,
		)
		context = ResearchExecutionContext(
			study_id=condition.study_id,
			condition_id=condition.condition_id,
			attempt_id=attempt_id,
			method=(
				"baseline"
				if condition.mode == "baseline"
				else "proposed"
			),
			study_output_dir=study_dir,
			condition_output_dir=attempt_dir,
			tracking_uri=str((attempt_dir / "mf").resolve()),
			experiment_name=f"BudgetAwareAutoML-{condition.study_id}",
		)
		attempt_dir.mkdir(parents=True, exist_ok=True)
		if load_error is not None:
			attempt = _failure_attempt(
				condition,
				load_error,
				execution_order=execution_order,
				dataset_content_hash=dataset_hash,
				dataset_task_type=task_type,
			)
			attempt = replace(attempt, attempt_id=attempt_id)
		else:
			authorization: object | None = None
			try:
				authorization = _activate_research_context(
					context,
					reservation=reservation,
					journal=journal,
					journal_record=journal_record,
				)
				attempt = _execute_loaded_condition(
					condition,
					data,
					trainer_factory=trainer_factory,
					execution_order=execution_order,
					dataset_content_hash=dataset_hash,
					dataset_task_type=task_type,
					research_context=context,
				)
			except Exception as error:
				attempt = _failure_attempt(
					condition,
					error,
					execution_order=execution_order,
					dataset_content_hash=dataset_hash,
					dataset_task_type=task_type,
					attempt_id=attempt_id,
				)
			finally:
				if authorization is not None:
					_deactivate_research_context(context, authorization)
		journal.finish(journal_record, attempt)
		attempts.append(attempt)
	return tuple(attempts)


def _study_configuration(
	conditions: Sequence[ExperimentCondition],
) -> dict[str, Any]:
	return {
		"schema_version": OUTPUT_SCHEMA_VERSION,
		"study_id": conditions[0].study_id,
		"conditions": [
			_condition_record(
				condition,
				dataset_content_hash(condition.dataset_path),
			)
			for condition in conditions
		],
	}


def _initialize_study(
	study_dir: Path,
	conditions: Sequence[ExperimentCondition],
	*,
	resume: bool,
) -> None:
	(study_dir / "logs").mkdir(parents=True, exist_ok=True)
	config = _study_configuration(conditions)
	config_path = study_dir / "config.json"
	manifest_path = study_dir / "experiment_manifest.json"
	if resume:
		if config_path.exists():
			existing_config = json.loads(config_path.read_text(encoding="utf-8"))
			if existing_config != to_json_safe(config):
				raise ValueError(
					"Resume configuration does not match the existing research study"
				)
		else:
			_atomic_write_json(config_path, config)
		if manifest_path.exists():
			manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
			manifest["status"] = "running"
			manifest["resumed_at"] = _utc_timestamp()
		else:
			manifest = {
				**config,
				"created_at": _utc_timestamp(),
				"status": "running",
				"attempt_counts": {
					"attempted_conditions": 0,
					"successful_attempts": 0,
					"failed_attempts": 0,
				},
			}
		_atomic_write_json(manifest_path, manifest)
		if not (study_dir / "attempts.json").exists():
			_atomic_write_json(
				study_dir / "attempts.json",
				{
					"schema_version": OUTPUT_SCHEMA_VERSION,
					"study_id": conditions[0].study_id,
					"attempts": [],
				},
			)
		return
	_atomic_write_json(config_path, config)
	_atomic_write_json(
		manifest_path,
		{
			**config,
			"created_at": _utc_timestamp(),
			"status": "running",
			"attempt_counts": {
				"attempted_conditions": 0,
				"successful_attempts": 0,
				"failed_attempts": 0,
			},
		},
	)
	_atomic_write_json(
		study_dir / "attempts.json",
		{
			"schema_version": OUTPUT_SCHEMA_VERSION,
			"study_id": conditions[0].study_id,
			"attempts": [],
		},
	)


def _finalize_study(
	study_dir: Path,
	conditions: Sequence[ExperimentCondition],
	records: Sequence[Mapping[str, Any]],
) -> None:
	latest: dict[str, Mapping[str, Any]] = {}
	resolved_task_types: dict[str, str] = {}
	for record in records:
		condition_id = str(record.get("condition_id"))
		latest[condition_id] = record
		task_type = record.get("task_type")
		if isinstance(task_type, str):
			resolved_task_types[condition_id] = task_type
	failed = any(
		latest.get(condition.condition_id, {}).get("status") != "Completed"
		for condition in conditions
	)
	manifest_path = study_dir / "experiment_manifest.json"
	manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
	for condition_record in manifest.get("conditions", []):
		if not isinstance(condition_record, dict):
			continue
		task_type = resolved_task_types.get(
			str(condition_record.get("condition_id"))
		)
		if task_type is not None:
			condition_record["task_type"] = task_type
	manifest.update(
		{
			"status": "failed" if failed else "completed",
			"completed_at": _utc_timestamp(),
			"attempt_counts": {
				"attempted_conditions": len(records),
				"successful_attempts": sum(
					record.get("status") == "Completed" for record in records
				),
				"failed_attempts": sum(
					record.get("status") == "Failed" for record in records
				),
			},
		}
	)
	_atomic_write_json(manifest_path, manifest)


def _sanitize_string(value: str) -> str:
	value = _SECRET_ASSIGNMENT.sub(r"\1\2[REDACTED]", value)
	value = _WINDOWS_PATH.sub(lambda match: Path(match.group(0)).name, value)
	return _HOME_PATH.sub(
		lambda match: Path(match.group(0)).name,
		value,
	)


def to_json_safe(value: Any, *, field_name: str | None = None) -> Any:
	"""Normalize supported values deterministically without hiding invalid data."""
	if field_name is not None and _SECRET_KEY.search(field_name):
		return "[REDACTED]"
	if value is None or isinstance(value, (bool, int)):
		return value
	if isinstance(value, float):
		if math.isfinite(value):
			return value
		return {"non_finite_float": str(value)}
	if isinstance(value, str):
		return _sanitize_string(value)
	if isinstance(value, Enum):
		return to_json_safe(value.value, field_name=field_name)
	if isinstance(value, Path):
		return _sanitize_string(value.name)
	if is_dataclass(value) and not isinstance(value, type):
		return {
			field.name: to_json_safe(
				getattr(value, field.name),
				field_name=field.name,
			)
			for field in sorted(fields(value), key=lambda item: item.name)
		}
	if isinstance(value, Mapping):
		items: list[tuple[str, Any]] = []
		seen: set[str] = set()
		for key, item in value.items():
			string_key = _sanitize_string(str(key))
			if string_key in seen:
				raise ValueError("Mapping keys collide after JSON-safe conversion")
			seen.add(string_key)
			items.append(
				(string_key, to_json_safe(item, field_name=string_key))
			)
		return {key: item for key, item in sorted(items)}
	if isinstance(value, (list, tuple)):
		return [to_json_safe(item) for item in value]
	if isinstance(value, (set, frozenset)):
		items = [to_json_safe(item) for item in value]
		return sorted(
			items,
			key=lambda item: json.dumps(
				item,
				sort_keys=True,
				separators=(",", ":"),
				allow_nan=False,
			),
		)
	item_method = getattr(value, "item", None)
	if callable(item_method) and type(value).__module__.startswith("numpy"):
		return to_json_safe(item_method(), field_name=field_name)
	if hasattr(value, "isoformat") and callable(value.isoformat):
		return _sanitize_string(value.isoformat())
	raise TypeError(f"Unsupported JSON value type: {type(value).__qualname__}")


def serialize_json(value: Any) -> str:
	"""Serialize JSON-safe values with stable ordering and strict JSON numbers."""
	return json.dumps(
		to_json_safe(value),
		ensure_ascii=False,
		allow_nan=False,
		sort_keys=True,
		indent=2,
	) + "\n"


def _dataset_source_identity(dataset_path: Path) -> str:
	"""Persist a stable source identity without exposing the local filesystem path."""
	return "path-sha256:" + hashlib.sha256(
		str(dataset_path.resolve()).encode("utf-8")
	).hexdigest()


def _condition_record(
	condition: ExperimentCondition,
	dataset_hash: str | None,
	task_type: Any = None,
) -> dict[str, Any]:
	return {
		"study_id": condition.study_id,
		"condition_id": condition.condition_id,
		"replicate_id": condition.replicate_id,
		"dataset_name": condition.dataset_name,
		"dataset_filename": condition.dataset_path.name,
		"dataset_source_identity": _dataset_source_identity(condition.dataset_path),
		"dataset_content_hash": dataset_hash,
		"target_column": condition.target_column,
		"task_type": task_type,
		"mode": condition.mode,
		"method": (
			"baseline"
			if condition.mode == "baseline"
			else "proposed"
		),
		"seed": condition.seed,
		"requested_training_budget_seconds": condition.time_budget,
	}


def _attempt_record(attempt: ExperimentAttempt) -> dict[str, Any]:
	condition = attempt.condition
	record: dict[str, Any] = {
		"schema_version": attempt.output_schema_version,
		"study_id": condition.study_id,
		"condition_id": condition.condition_id,
		"replicate_id": condition.replicate_id,
		"execution_order": attempt.execution_order,
		"dataset_name": condition.dataset_name,
		"dataset_filename": condition.dataset_path.name,
		"dataset_source_identity": _dataset_source_identity(condition.dataset_path),
		"dataset_content_hash": attempt.dataset_content_hash,
		"target_column": condition.target_column,
		"task_type": attempt.dataset_task_type,
		"mode": condition.mode,
		"method": (
			"baseline"
			if condition.mode == "baseline"
			else "proposed"
		),
		"seed": condition.seed,
		"requested_training_budget_seconds": condition.time_budget,
		"status": attempt.status,
	}
	if attempt.status == "success":
		record["trainer_result"] = attempt.trainer_result
	else:
		record["failure"] = {
			"type": attempt.failure_type,
			"reason": attempt.failure_reason,
		}
		if attempt.failure_diagnostic is not None:
			record["failure"]["diagnostic"] = attempt.failure_diagnostic
	return record


def _utc_timestamp() -> str:
	return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	with tempfile.NamedTemporaryFile(
		mode="w",
		encoding="utf-8",
		newline="\n",
		prefix=f".{path.name}.",
		suffix=".tmp",
		dir=path.parent,
		delete=False,
	) as stream:
		temporary = Path(stream.name)
		try:
			stream.write(serialize_json(value))
			stream.flush()
			os.fsync(stream.fileno())
		except Exception:
			temporary.unlink(missing_ok=True)
			raise
	try:
		os.replace(temporary, path)
	except Exception:
		temporary.unlink(missing_ok=True)
		raise


class ResearchStudyReservation:
	"""Cross-process exclusive reservation for one study output directory."""

	def __init__(
		self,
		output_dir: str | Path,
		*,
		study_id: str,
		resume: bool = False,
	) -> None:
		self.output_dir = validate_output_directory(
			output_dir,
			study_id=study_id,
			resume=resume,
		)
		self.study_id = study_id
		self.resume = resume
		self._stream: Any | None = None
		self._id_stream: Any | None = None
		self._path_locked = False
		self._id_locked = False

	def _study_id_lock_path(self) -> Path:
		project_root = Path(__file__).resolve().parents[2]
		identity = hashlib.sha256(
			f"{project_root}|{self.study_id}".encode("utf-8")
		).hexdigest()
		return (
			Path(tempfile.gettempdir())
			/ "budgetaware_automl_research_locks"
			/ f"{identity}.lock"
		)

	@staticmethod
	def _lock_stream(stream: Any) -> None:
		stream.seek(0, os.SEEK_END)
		if stream.tell() == 0:
			stream.write(b"\0")
			stream.flush()
		stream.seek(0)
		if os.name == "nt":
			import msvcrt

			msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
		else:
			import fcntl

			fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

	@staticmethod
	def _unlock_stream(stream: Any) -> None:
		stream.seek(0)
		if os.name == "nt":
			import msvcrt

			msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
		else:
			import fcntl

			fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

	def __enter__(self) -> ResearchStudyReservation:
		created = False
		if not self.output_dir.exists():
			self.output_dir.parent.mkdir(parents=True, exist_ok=True)
			try:
				self.output_dir.mkdir()
				created = True
			except FileExistsError as error:
				raise RuntimeError(
					"Another process reserved this research study"
				) from error
		with _ACTIVE_STUDY_PATHS_LOCK:
			if (
				self.output_dir in _ACTIVE_STUDY_PATHS
				or self.study_id in _ACTIVE_STUDY_IDS
			):
				if created:
					try:
						self.output_dir.rmdir()
					except OSError:
						pass
				raise RuntimeError(
					"Another process currently holds this research study reservation"
				)
			_ACTIVE_STUDY_PATHS.add(self.output_dir)
			_ACTIVE_STUDY_IDS.add(self.study_id)
		try:
			id_lock_path = self._study_id_lock_path()
			id_lock_path.parent.mkdir(parents=True, exist_ok=True)
			self._id_stream = id_lock_path.open("a+b")
			self._lock_stream(self._id_stream)
			self._id_locked = True
			self._stream = (self.output_dir / ".reservation.lock").open("a+b")
			self._lock_stream(self._stream)
			self._path_locked = True
			self._validate_study_state()
			return self
		except (OSError, BlockingIOError) as error:
			self.__exit__(None, None, None)
			if created:
				try:
					self.output_dir.rmdir()
				except OSError:
					pass
			raise RuntimeError(
				"Another process currently holds this research study reservation"
			) from error
		except Exception:
			self.__exit__(None, None, None)
			raise

	def assert_active(self) -> None:
		"""Verify this reservation still owns its process-local and file locks."""
		with _ACTIVE_STUDY_PATHS_LOCK:
			if (
				not self._id_locked
				or not self._path_locked
				or self.output_dir not in _ACTIVE_STUDY_PATHS
				or self.study_id not in _ACTIVE_STUDY_IDS
			):
				raise RuntimeError(
					"Research study reservation is not active"
				)

	def _validate_study_state(self) -> None:
		manifest_path = self.output_dir / "experiment_manifest.json"
		if not self.resume:
			if any(
				item.name != ".reservation.lock"
				for item in self.output_dir.iterdir()
			):
				raise FileExistsError(
					f"Research output already exists: {self.output_dir}"
				)
			return
		matching_identity_document = False
		for filename in ("config.json", "attempts.json"):
			identity_path = self.output_dir / filename
			if not identity_path.is_file():
				continue
			identity_document = json.loads(
				identity_path.read_text(encoding="utf-8")
			)
			if not isinstance(identity_document, dict):
				raise ValueError(
					"Existing research output has invalid identity metadata"
				)
			identity_study_id = identity_document.get("study_id")
			if (
				identity_study_id is not None
				and identity_study_id != self.study_id
			):
				raise ValueError("Existing research output belongs to another study")
			if (
				self.output_dir.name != self.study_id
				and identity_study_id != self.study_id
			):
				raise ValueError(
					"Aliased research output has incomplete study identity metadata"
				)
			matching_identity_document = (
				matching_identity_document
				or identity_study_id == self.study_id
			)
		if not manifest_path.is_file():
			allowed = {".reservation.lock", "logs", "config.json", "attempts.json"}
			if any(item.name not in allowed for item in self.output_dir.iterdir()):
				raise FileExistsError(
					"Only a research study with recoverable initialization state "
					"can be resumed"
				)
			if (
				self.output_dir.name != self.study_id
				and not matching_identity_document
			):
				raise ValueError(
					"Aliased research output cannot be resumed without matching "
					"study identity metadata"
				)
			return
		manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
		if manifest.get("study_id") != self.study_id:
			raise ValueError("Existing research output belongs to another study")
		if manifest.get("status") == "completed":
			raise FileExistsError("A completed research study cannot be overwritten")
		if manifest.get("status") not in {"running", "failed", "interrupted"}:
			raise ValueError("Existing research study has an invalid state")

	def __exit__(self, *_: Any) -> None:
		unlock_error: OSError | None = None
		for stream, locked in (
			(self._stream, self._path_locked),
			(self._id_stream, self._id_locked),
		):
			if stream is None:
				continue
			try:
				if locked:
					self._unlock_stream(stream)
			except OSError as error:
				if unlock_error is None:
					unlock_error = error
			finally:
				stream.close()
		self._stream = None
		self._id_stream = None
		self._path_locked = False
		self._id_locked = False
		with _ACTIVE_STUDY_PATHS_LOCK:
			_ACTIVE_STUDY_PATHS.discard(self.output_dir)
			_ACTIVE_STUDY_IDS.discard(self.study_id)
		if unlock_error is not None:
			raise unlock_error


class _AttemptJournal:
	"""Atomically persist every state change for every condition attempt."""

	def __init__(self, study_dir: Path, conditions: Sequence[ExperimentCondition]):
		self.study_dir = study_dir
		self.path = study_dir / "attempts.json"
		self.conditions = conditions
		if self.path.exists():
			document = json.loads(self.path.read_text(encoding="utf-8"))
			self.records = document.get("attempts", [])
			if not isinstance(self.records, list):
				raise ValueError("Research attempts document is invalid")
		else:
			self.records: list[dict[str, Any]] = []
			self._persist()
		self._recover_nonterminal_attempts()

	def _persist(self) -> None:
		_atomic_write_json(
			self.path,
			{
				"schema_version": OUTPUT_SCHEMA_VERSION,
				"study_id": self.conditions[0].study_id,
				"attempts": self.records,
			},
		)

	def _transition(self, record: dict[str, Any], status: str) -> None:
		record["status"] = status
		record.setdefault("state_history", []).append(
			{"status": status, "at": _utc_timestamp()}
		)
		self._persist()

	def assert_running_attempt(self, record: Mapping[str, Any]) -> None:
		"""Require the exact journal-owned record to be in its running state."""
		if not any(candidate is record for candidate in self.records):
			raise RuntimeError("Attempt record does not belong to this journal")
		if (
			record.get("study_id") != self.conditions[0].study_id
			or record.get("status") != "Running"
		):
			raise RuntimeError("Attempt record is not a running journal entry")

	def _recover_nonterminal_attempts(self) -> None:
		changed = False
		for record in self.records:
			if record.get("status") in {"Pending", "Running"}:
				old_status = record["status"]
				record["status"] = "Interrupted"
				record["interruption_reason"] = (
					"Process ended before this condition attempt reached a "
					"terminal state."
				)
				record.setdefault("state_history", []).append(
					{"status": "Interrupted", "at": _utc_timestamp()}
				)
				record["interrupted_from"] = old_status
				changed = True
		if changed:
			self._persist()

	def has_completed_attempt(self, condition_id: str) -> bool:
		return any(
			record.get("condition_id") == condition_id
			and record.get("status") == "Completed"
			for record in self.records
		)

	def begin(
		self,
		condition: ExperimentCondition,
		*,
		attempt_id: str,
		execution_order: int,
		dataset_hash: str | None,
		task_type: str | None,
		attempt_dir: Path,
	) -> dict[str, Any]:
		record = {
			**_condition_record(condition, dataset_hash, task_type),
			"attempt_id": attempt_id,
			"execution_order": execution_order,
			"status": "Pending",
			"attempt_output": str(attempt_dir.relative_to(self.study_dir)),
			"state_history": [],
		}
		self.records.append(record)
		self._transition(record, "Pending")
		record["started_at"] = _utc_timestamp()
		self._transition(record, "Running")
		return record

	def finish(
		self,
		record: dict[str, Any],
		attempt: ExperimentAttempt,
	) -> None:
		record["finished_at"] = _utc_timestamp()
		if attempt.status == "success":
			record["result"] = attempt.trainer_result
			record["result_path"] = (
				Path(record["attempt_output"]) / "result.json"
			).as_posix()
			attempt_dir = self.study_dir / record["attempt_output"]
			_atomic_write_json(
				attempt_dir / "result.json",
				{
					"study_id": attempt.condition.study_id,
					"condition_id": attempt.condition.condition_id,
					"attempt_id": attempt.attempt_id,
					"method": (
						"baseline"
						if attempt.condition.mode == "baseline"
						else "proposed"
					),
					"result": attempt.trainer_result or {},
				},
			)
			self._transition(record, "Completed")
			condition_dir = self.study_dir / "conditions" / attempt.condition.condition_id
			if attempt.trainer_result is not None:
				_write_if_missing(
					condition_dir / "result.json",
					serialize_json(
						{
							"study_id": attempt.condition.study_id,
							"condition_id": attempt.condition.condition_id,
							"attempt_id": attempt.attempt_id,
							"result": attempt.trainer_result,
						}
					),
				)
			for source_name, target_name in (
				("metrics.md", "metrics.md"),
				("split.md", "split.md"),
			):
				source = attempt_dir / "reports" / source_name
				if source.is_file():
					_write_if_missing(
						condition_dir / "reports" / target_name,
						source.read_text(encoding="utf-8"),
					)
		else:
			record["failure"] = {
				"type": attempt.failure_type,
				"reason": attempt.failure_reason,
				"diagnostic": attempt.failure_diagnostic,
			}
			self._transition(record, "Failed")


def _write_if_missing(path: Path, content: str) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	try:
		with path.open("x", encoding="utf-8", newline="\n") as output:
			output.write(content)
			output.flush()
			os.fsync(output.fileno())
	except FileExistsError:
		return


def validate_output_directory(
	output_dir: str | Path,
	*,
	overwrite: bool = False,
	study_id: str | None = None,
	resume: bool = False,
) -> Path:
	"""Validate the destination before any training or output mutation."""
	path = Path(output_dir)
	if ".." in path.parts:
		raise ValueError("Research output path cannot contain traversal components")
	if path.is_symlink():
		raise ValueError("Research output destination cannot be a symbolic link")
	path = path.resolve()
	root = RESEARCH_OUTPUT_ROOT.resolve()
	try:
		relative_path = path.relative_to(root)
	except ValueError as error:
		raise ValueError(
			f"Research output must be contained within the research root: {root}"
		) from error
	if not relative_path.parts:
		raise ValueError("Research output must be a child of the research root")
	if overwrite:
		raise ValueError("Research study artifacts cannot be overwritten")
	if study_id is not None:
		validate_research_identifier(study_id, "study_id")
	validate_research_identifier(path.name, "output directory name")
	protected_study_id = "phase3_comparison_iris_seed42_30s_v6"
	project_root = Path(__file__).resolve().parents[2]
	protected_path = (
		project_root / "research_runs" / protected_study_id
	).resolve()
	if path == protected_path or (
		study_id is not None and study_id == protected_study_id
	):
		raise ValueError("The protected V6 research study cannot be reused")
	if path.exists():
		if not path.is_dir():
			raise ValueError("Research output destination must be a directory")
		if not resume:
			if any(item.name != ".reservation.lock" for item in path.iterdir()):
				raise FileExistsError(f"Research output already exists: {path}")
			return path
		manifest_path = path / "experiment_manifest.json"
		if not manifest_path.is_file():
			allowed = {".reservation.lock", "logs", "config.json", "attempts.json"}
			if any(item.name not in allowed for item in path.iterdir()):
				raise FileExistsError(
					"Only a research study with recoverable initialization state "
					"can be resumed"
				)
			return path
		manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
		if manifest.get("status") == "completed":
			raise FileExistsError("A completed research study cannot be overwritten")
	parent = path.parent
	if parent.exists() and not parent.is_dir():
		raise ValueError("Research output parent must be a directory")
	return path


def write_batch_results(
	conditions: Sequence[ExperimentCondition],
	attempts: Sequence[ExperimentAttempt],
	output_dir: str | Path,
	*,
	overwrite: bool = False,
) -> Path:
	"""Persist one complete batch as a manifest and ordered attempt document."""
	if not conditions:
		raise ValueError("At least one experiment condition must be provided")
	if overwrite:
		raise ValueError("Research study artifacts cannot be overwritten")
	destination = Path(output_dir)
	with ResearchStudyReservation(
		destination,
		study_id=destination.name,
		resume=False,
	) as reservation:
		return _write_batch_results_reserved(
			conditions,
			attempts,
			reservation.output_dir,
		)


def _write_batch_results_reserved(
	conditions: Sequence[ExperimentCondition],
	attempts: Sequence[ExperimentAttempt],
	destination: Path,
) -> Path:
	if not conditions or len(conditions) != len(attempts):
		raise ValueError("Each non-empty condition must have exactly one attempt")
	if any(not isinstance(condition, ExperimentCondition) for condition in conditions):
		raise TypeError("conditions must contain ExperimentCondition values")
	if len({condition.study_id for condition in conditions}) != 1:
		raise ValueError("All conditions in a batch must share one study_id")
	for index, (condition, attempt) in enumerate(
		zip(conditions, attempts, strict=True),
		start=1,
	):
		if attempt.condition != condition:
			raise ValueError("Attempt conditions must match the supplied order")
		if attempt.execution_order != index:
			raise ValueError("Attempt execution_order must match batch order")

	attempt_records = [_attempt_record(attempt) for attempt in attempts]
	condition_records = [
		_condition_record(
			condition,
			attempt.dataset_content_hash,
			attempt.dataset_task_type,
		)
		for condition, attempt in zip(conditions, attempts, strict=True)
	]
	manifest = {
		"schema_version": OUTPUT_SCHEMA_VERSION,
		"study_id": conditions[0].study_id,
		"created_at": _utc_timestamp(),
		"conditions": condition_records,
		"requested": {
			"budgets_seconds": sorted({condition.time_budget for condition in conditions}),
			"seeds": sorted({condition.seed for condition in conditions}),
			"modes": sorted(
				{condition.mode for condition in conditions},
				key=_MODE_ORDER.__getitem__,
			),
		},
		"attempt_counts": {
			"attempted_conditions": len(attempts),
			"successful_attempts": sum(
				attempt.status == "success" for attempt in attempts
			),
			"failed_attempts": sum(
				attempt.status == "failure" for attempt in attempts
			),
		},
	}

	stage = Path(
		tempfile.mkdtemp(prefix=f".{destination.name}.stage-", dir=destination)
	)
	try:
		(stage / "attempts.json").write_text(
			serialize_json(
				{
					"schema_version": OUTPUT_SCHEMA_VERSION,
					"attempts": attempt_records,
				}
			),
			encoding="utf-8",
		)
		(stage / "experiment_manifest.json").write_text(
			serialize_json(manifest),
			encoding="utf-8",
		)
		manifest_path = destination / "experiment_manifest.json"
		attempts_path = destination / "attempts.json"
		os.replace(stage / "attempts.json", attempts_path)
		os.replace(stage / "experiment_manifest.json", manifest_path)
	except Exception:
		if stage.exists():
			for staged_file in stage.iterdir():
				if staged_file.is_file():
					staged_file.unlink()
			stage.rmdir()
		raise
	stage.rmdir()
	return destination
