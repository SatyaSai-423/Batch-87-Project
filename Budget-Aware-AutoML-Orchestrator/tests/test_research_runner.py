"""Tests for explicit, non-parallel research condition orchestration."""

import importlib
import importlib.util
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path
import sys
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
import pytest

import automl.data_loader as data_loader_module
import automl.research.runner as runner_module
import automl.telemetry_components.calibrated_process_energy as calibrated_energy_module
import automl.trainer as trainer_module
import scripts.run_research_experiments as research_cli
from automl.research.runner import (
	OUTPUT_SCHEMA_VERSION,
	ExperimentAttempt,
	ExperimentCondition,
	ResearchDataset,
	dataset_content_hash,
	expand_conditions,
	run_condition,
	run_conditions,
	serialize_json,
	write_batch_results,
)
from automl.research_context import ResearchExecutionContext
from automl.trainer import AutoMLTrainer


def _dataset_file(path: Path, *, rows: int = 20) -> Path:
	pd.DataFrame(
		{
			"feature": list(range(rows)),
			"target": [0, 1] * (rows // 2),
		}
	).to_csv(path, index=False)
	return path


def _condition(path: Path, **updates: Any) -> ExperimentCondition:
	values: dict[str, Any] = {
		"study_id": "study-1",
		"condition_id": "condition-1",
		"dataset_path": path,
		"dataset_name": path.stem,
		"target_column": "target",
		"mode": "baseline",
		"seed": 42,
		"time_budget": 10,
		"replicate_id": "replicate-1",
	}
	values.update(updates)
	return ExperimentCondition(**values)


@pytest.fixture(autouse=True)
def _use_temporary_research_root(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(runner_module, "RESEARCH_OUTPUT_ROOT", tmp_path)


def test_condition_validation_rejects_invalid_modes_seeds_budgets_and_config(
	tmp_path: Path,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	dataset = ResearchDataset(dataset_path, "target")

	with pytest.raises(ValueError, match="mode"):
		_condition(dataset_path, mode="unknown")
	with pytest.raises(ValueError, match="seed"):
		_condition(dataset_path, seed=-1)
	with pytest.raises(ValueError, match="seed"):
		_condition(dataset_path, seed=True)
	with pytest.raises(ValueError, match="time_budget"):
		_condition(dataset_path, time_budget=0)
	with pytest.raises(ValueError, match="target_column"):
		ResearchDataset(dataset_path, "")
	with pytest.raises(ValueError, match="does not exist"):
		ResearchDataset(tmp_path / "missing.csv", "target")
	with pytest.raises(ValueError, match="modes"):
		expand_conditions(
			study_id="study-1",
			datasets=[dataset],
			modes=["baseline", "invalid"],
			seeds=[42],
			time_budgets=[10],
			replicate_ids=["replicate-1"],
		)


def test_condition_expansion_has_deterministic_order_and_ids(
	tmp_path: Path,
) -> None:
	iris_path = _dataset_file(tmp_path / "iris.csv")
	auto_path = _dataset_file(tmp_path / "auto.csv")
	datasets = [
		ResearchDataset(iris_path, "target"),
		ResearchDataset(auto_path, "target"),
	]
	common = {
		"study_id": "study-1",
		"modes": ["contribution", "baseline"],
		"seeds": [43, 42],
		"time_budgets": [20, 10],
		"replicate_ids": ["replicate-b", "replicate-a"],
	}
	first = expand_conditions(datasets=datasets, **common)
	second = expand_conditions(datasets=list(reversed(datasets)), **common)

	assert first == second
	assert [condition.condition_id for condition in first] == [
		f"condition-{index:06d}" for index in range(1, len(first) + 1)
	]
	assert [
		(
			condition.dataset_name,
			condition.mode,
			condition.seed,
			condition.time_budget,
			condition.replicate_id,
		)
		for condition in first[:8]
	] == [
		("auto", "baseline", 42, 10, "replicate-a"),
		("auto", "baseline", 42, 10, "replicate-b"),
		("auto", "baseline", 42, 20, "replicate-a"),
		("auto", "baseline", 42, 20, "replicate-b"),
		("auto", "baseline", 43, 10, "replicate-a"),
		("auto", "baseline", 43, 10, "replicate-b"),
		("auto", "baseline", 43, 20, "replicate-a"),
		("auto", "baseline", 43, 20, "replicate-b"),
	]


def test_comparison_methods_keep_independent_30_second_budgets(
	tmp_path: Path,
) -> None:
	dataset = ResearchDataset(_dataset_file(tmp_path / "iris.csv"), "target")

	conditions = expand_conditions(
		study_id="comparison-30s",
		datasets=[dataset],
		modes=["baseline", "contribution"],
		seeds=[42],
		time_budgets=[30],
		replicate_ids=["replicate-001"],
	)

	assert [condition.mode for condition in conditions] == [
		"baseline",
		"contribution",
	]
	assert [condition.time_budget for condition in conditions] == [30, 30]


def test_default_seed_42_preserves_trainer_split_behavior(tmp_path: Path) -> None:
	data_path = _dataset_file(tmp_path / "data.csv")
	data = pd.read_csv(data_path)

	default_trainer = AutoMLTrainer(data, target_column="target")
	explicit_trainer = AutoMLTrainer(data, target_column="target", random_seed=42)

	assert default_trainer.random_seed == 42
	assert explicit_trainer.random_seed == 42
	for default_split, explicit_split in zip(
		default_trainer._split_data(),
		explicit_trainer._split_data(),
		strict=True,
	):
		if isinstance(default_split, pd.DataFrame):
			pd.testing.assert_frame_equal(default_split, explicit_split)
		else:
			pd.testing.assert_series_equal(default_split, explicit_split)


def test_explicit_seed_reaches_runner_trainer_and_trainer_split(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	condition = _condition(dataset_path, seed=73)
	received: dict[str, Any] = {}

	class FakeTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			received["seed"] = kwargs["random_seed"]
			received["research_context"] = kwargs["research_context"]
			received["trainer_seed"] = AutoMLTrainer(
				data,
				target_column=kwargs["target_column"],
				random_seed=kwargs["random_seed"],
			).random_seed

		def run(self) -> dict[str, Any]:
			return {"status": "controlled"}

	monkeypatch.setenv("OPTUNA_ENABLED", "false")
	attempt = run_condition(
		condition,
		output_dir=tmp_path / condition.study_id,
		trainer_factory=FakeTrainer,
	)

	trainer = AutoMLTrainer(pd.read_csv(dataset_path), "target", random_seed=73)
	split_73 = trainer._split_data()
	trainer_42 = AutoMLTrainer(pd.read_csv(dataset_path), "target", random_seed=42)
	split_42 = trainer_42._split_data()
	assert received["seed"] == 73
	assert received["trainer_seed"] == 73
	assert isinstance(received["research_context"], ResearchExecutionContext)
	assert received["research_context"].study_id == condition.study_id
	journal = json.loads(
		(tmp_path / condition.study_id / "attempts.json").read_text(
			encoding="utf-8"
		)
	)
	assert journal["attempts"][0]["status"] == "Completed"
	assert attempt.status == "success"
	assert trainer.random_seed == 73
	assert trainer._data_split_id(
		split_73[0],
		split_73[1],
		split_73[3],
		split_73[4],
	) != trainer_42._data_split_id(
		split_42[0],
		split_42[1],
		split_42[3],
		split_42[4],
	)


@pytest.mark.parametrize(
	("mode", "expected_algorithm_mode"),
	[("baseline", "baseline"), ("contribution", "proposed")],
)
def test_research_runner_passes_explicit_algorithm_mode(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	mode: str,
	expected_algorithm_mode: str,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	monkeypatch.setenv("OPTUNA_ENABLED", "original-value")
	observed: list[str] = []
	contexts: list[ResearchExecutionContext] = []
	expected_result = {"score": 0.75, "resource_telemetry": {"source": "mock"}}

	class FakeTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			observed.append(kwargs["algorithm_mode"])
			context = kwargs["research_context"]
			context.assert_active()
			contexts.append(context)

		def run(self) -> dict[str, Any]:
			contexts[-1].assert_active()
			observed.append(os.environ["OPTUNA_ENABLED"])
			return expected_result

	attempt = run_condition(
		_condition(dataset_path, mode=mode),
		output_dir=tmp_path / "study-1",
		trainer_factory=FakeTrainer,
	)

	assert observed == [expected_algorithm_mode, "original-value"]
	assert os.environ["OPTUNA_ENABLED"] == "original-value"
	assert attempt.status == "success"
	assert attempt.trainer_result is expected_result
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		contexts[0].assert_active()


def test_mode_environment_is_restored_after_failure(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	monkeypatch.delenv("OPTUNA_ENABLED", raising=False)
	monkeypatch.setattr(
		calibrated_energy_module,
		"current_machine_metadata",
		lambda: {},
	)
	calibration_source = calibrated_energy_module.CalibratedProcessEnergySource(
		tmp_path / "missing-active.json"
	)

	class FailingTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			assert kwargs["algorithm_mode"] == "proposed"
			self.context = kwargs["research_context"]
			self.context.assert_active()
			self.failure_diagnostic = {
				"diagnostic_type": "FAILURE DIAGNOSTIC",
				"selected_validation_score": None,
				"held_out_test_metric": None,
			}

		def run(self) -> dict[str, Any]:
			self.context.assert_active()
			calibration_source.start()
			assert calibration_source.unavailability_reason is not None
			raise RuntimeError("controlled training failure")

	contexts: list[ResearchExecutionContext] = []
	original_trainer = FailingTrainer

	class ContextRecordingFailureTrainer(original_trainer):
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			super().__init__(data, **kwargs)
			contexts.append(self.context)

	attempt = run_condition(
		_condition(dataset_path, mode="contribution"),
		output_dir=tmp_path / "study-1",
		trainer_factory=ContextRecordingFailureTrainer,
	)

	assert attempt.status == "failure"
	assert attempt.failure_type == "RuntimeError"
	assert attempt.failure_reason == "controlled training failure"
	assert "FileNotFoundError" in calibration_source.unavailability_reason
	assert attempt.trainer_result is None
	assert attempt.failure_diagnostic == {
		"diagnostic_type": "FAILURE DIAGNOSTIC",
		"selected_validation_score": None,
		"held_out_test_metric": None,
		"dataset_content_hash": attempt.dataset_content_hash,
		"task_type": "classification",
	}
	assert not hasattr(attempt, "score")
	assert "OPTUNA_ENABLED" not in os.environ
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		contexts[0].assert_active()


def test_sequential_research_baseline_then_proposed_use_independent_modes(
	tmp_path: Path,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	conditions = (
		_condition(dataset_path, condition_id="baseline", mode="baseline"),
		_condition(
			dataset_path,
			condition_id="proposed",
			mode="contribution",
		),
	)
	modes: list[str] = []

	class ModeRecordingTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			modes.append(kwargs["algorithm_mode"])

		def run(self) -> dict[str, Any]:
			return {"mode": modes[-1]}

	attempts = run_conditions(
		conditions,
		trainer_factory=ModeRecordingTrainer,
		output_dir=tmp_path / "study-1",
	)

	assert modes == ["baseline", "proposed"]
	assert [attempt.status for attempt in attempts] == ["success", "success"]


def test_missing_target_is_rejected_before_trainer_construction(
	tmp_path: Path,
) -> None:
	dataset_path = tmp_path / "data.csv"
	pd.DataFrame({"feature": [1, 2]}).to_csv(dataset_path, index=False)
	trainer_called = False

	def trainer_factory(*args: Any, **kwargs: Any) -> Any:
		nonlocal trainer_called
		trainer_called = True
		raise AssertionError("Training must not start for a missing target")

	with pytest.raises(ValueError, match="Target column not found"):
		run_condition(
			_condition(dataset_path),
			output_dir=tmp_path / "study-1",
			trainer_factory=trainer_factory,
		)
	assert trainer_called is False


def test_condition_list_is_preflighted_before_any_training(
	tmp_path: Path,
) -> None:
	valid_path = _dataset_file(tmp_path / "valid.csv")
	missing_target_path = tmp_path / "missing-target.csv"
	pd.DataFrame({"feature": [1, 2]}).to_csv(missing_target_path, index=False)
	trainer_called = False

	def trainer_factory(*args: Any, **kwargs: Any) -> Any:
		nonlocal trainer_called
		trainer_called = True
		raise AssertionError("Training must not start before condition preflight")

	with pytest.raises(ValueError, match="Target column not found"):
		run_conditions(
			(
				_condition(valid_path, condition_id="valid"),
				_condition(missing_target_path, condition_id="invalid"),
			),
			trainer_factory=trainer_factory,
			output_dir=tmp_path / "study-1",
		)
	assert trainer_called is False


def test_conditions_run_sequentially_in_supplied_order(tmp_path: Path) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	conditions = (
		_condition(dataset_path, condition_id="first"),
		_condition(dataset_path, condition_id="second", seed=43),
	)
	observed: list[int] = []

	class FakeTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			observed.append(kwargs["random_seed"])

		def run(self) -> dict[str, Any]:
			return {"score": 0.5}

	attempts = run_conditions(
		conditions,
		trainer_factory=FakeTrainer,
		output_dir=tmp_path / "study-1",
	)

	assert observed == [42, 43]
	assert [attempt.condition.condition_id for attempt in attempts] == [
		"first",
		"second",
	]


def test_importing_runner_does_not_execute_training_or_load_datasets(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	calls: list[str] = []

	class ForbiddenDependency:
		def __init__(self, *args: Any, **kwargs: Any) -> None:
			calls.append("constructed")
			raise AssertionError("Import must not execute a run")

	monkeypatch.setattr(data_loader_module, "DataLoader", ForbiddenDependency)
	monkeypatch.setattr(trainer_module, "AutoMLTrainer", ForbiddenDependency)
	spec = importlib.util.spec_from_file_location(
		"research_runner_import_check",
		runner_module.__file__,
	)
	assert spec is not None and spec.loader is not None
	fresh_module = importlib.util.module_from_spec(spec)
	monkeypatch.setitem(sys.modules, spec.name, fresh_module)
	spec.loader.exec_module(fresh_module)
	assert calls == []


class _ExampleMode(Enum):
	BASELINE = "baseline"


def _attempts_for_conditions(
	conditions: tuple[ExperimentCondition, ...],
	statuses: tuple[str, ...] | None = None,
) -> tuple[ExperimentAttempt, ...]:
	selected_statuses = statuses or tuple("success" for _ in conditions)
	attempts: list[ExperimentAttempt] = []
	for index, (condition, status) in enumerate(
		zip(conditions, selected_statuses, strict=True),
		start=1,
	):
		dataset_hash = dataset_content_hash(condition.dataset_path)
		if status == "success":
			attempts.append(
				ExperimentAttempt(
					condition=condition,
					status="success",
					trainer_result={
						"score": np.float64(0.75),
						"resource_telemetry": {
							"energy_wh": None,
							"energy_status": "unavailable",
						},
						"training_mode": condition.mode,
					},
					execution_order=index,
					dataset_content_hash=dataset_hash,
					dataset_task_type="classification",
				)
			)
		else:
			attempts.append(
				ExperimentAttempt(
					condition=condition,
					status="failure",
					failure_type="RuntimeError",
					failure_reason="controlled failure",
					execution_order=index,
					dataset_content_hash=dataset_hash,
					dataset_task_type=None,
				)
			)
	return tuple(attempts)


def test_json_serializer_is_deterministic_and_preserves_safe_values(
	tmp_path: Path,
) -> None:
	value = {
		"z": (np.int64(4), _ExampleMode.BASELINE, None, Path("C:/private/data.csv")),
		"password": "do-not-persist",
		"api_key": "sensitive",
		"result": float("inf"),
		"reason": r"failed at C:\Users\private\dataset.csv",
	}

	first = serialize_json(value)
	second = serialize_json(dict(reversed(list(value.items()))))

	assert first == second
	document = json.loads(first)
	assert document["z"] == [4, "baseline", None, "data.csv"]
	assert document["password"] == "[REDACTED]"
	assert document["api_key"] == "[REDACTED]"
	assert document["result"] == {"non_finite_float": "inf"}
	assert "C:\\Users\\private" not in first
	assert "do-not-persist" not in first
	assert "sensitive" not in first


def test_dataset_content_hash_uses_file_contents_not_path(
	tmp_path: Path,
) -> None:
	first_path = _dataset_file(tmp_path / "first.csv")
	second_path = tmp_path / "second.csv"
	second_path.write_bytes(first_path.read_bytes())

	assert dataset_content_hash(first_path) == dataset_content_hash(second_path)
	second_path.write_text(second_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
	assert dataset_content_hash(first_path) != dataset_content_hash(second_path)


def test_batch_persistence_is_deterministic_and_counts_outcomes(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	dataset_path = _dataset_file(tmp_path / "iris.csv")
	conditions = (
		_condition(dataset_path, condition_id="condition-success"),
		_condition(
			dataset_path,
			condition_id="condition-failure",
			mode="contribution",
			seed=43,
		),
	)
	attempts = _attempts_for_conditions(
		conditions,
		("success", "failure"),
	)
	attempts = (
		attempts[0],
		replace(
			attempts[1],
			failure_diagnostic={
				"diagnostic_type": "FAILURE DIAGNOSTIC",
				"optuna_status": "budget_limited_final_refit",
				"selected_validation_score": None,
				"held_out_test_metric": None,
			},
		),
	)
	monkeypatch.setattr(
		runner_module,
		"_utc_timestamp",
		lambda: "2026-10-29T00:00:00+00:00",
	)

	output = write_batch_results(
		conditions,
		attempts,
		tmp_path / "output",
	)
	manifest_text = (output / "experiment_manifest.json").read_text(
		encoding="utf-8"
	)
	manifest = json.loads(manifest_text)
	attempt_document = json.loads(
		(output / "attempts.json").read_text(encoding="utf-8")
	)

	assert manifest["schema_version"] == OUTPUT_SCHEMA_VERSION
	assert manifest["study_id"] == "study-1"
	assert manifest["attempt_counts"] == {
		"attempted_conditions": 2,
		"successful_attempts": 1,
		"failed_attempts": 1,
	}
	assert [item["condition_id"] for item in manifest["conditions"]] == [
		"condition-success",
		"condition-failure",
	]
	assert manifest["conditions"][0]["dataset_content_hash"].startswith("sha256:")
	assert [item["execution_order"] for item in attempt_document["attempts"]] == [
		1,
		2,
	]
	assert attempt_document["attempts"][0]["trainer_result"]["score"] == 0.75
	assert attempt_document["attempts"][0]["trainer_result"][
		"resource_telemetry"
	]["energy_wh"] is None
	assert attempt_document["attempts"][1]["failure"]["type"] == "RuntimeError"
	assert attempt_document["attempts"][1]["failure"]["reason"] == "controlled failure"
	assert attempt_document["attempts"][1]["failure"]["diagnostic"] == {
		"diagnostic_type": "FAILURE DIAGNOSTIC",
		"optuna_status": "budget_limited_final_refit",
		"selected_validation_score": None,
		"held_out_test_metric": None,
	}
	assert (
		manifest["conditions"][0]["dataset_source_identity"]
		== "path-sha256:"
		+ hashlib.sha256(
			str(dataset_path.resolve()).encode("utf-8")
		).hexdigest()
	)


def test_experiment_manifest_is_deterministic_for_fixed_creation_time(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	conditions = (_condition(dataset_path),)
	attempts = _attempts_for_conditions(conditions)
	monkeypatch.setattr(
		runner_module,
		"_utc_timestamp",
		lambda: "2026-10-29T00:00:00+00:00",
	)

	first = write_batch_results(
		conditions,
		attempts,
		tmp_path / "first-output",
	)
	second = write_batch_results(
		conditions,
		attempts,
		tmp_path / "second-output",
	)

	assert (first / "experiment_manifest.json").read_bytes() == (
		second / "experiment_manifest.json"
	).read_bytes()


def test_batch_output_protects_existing_destination_from_overwrite(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	dataset_path = _dataset_file(tmp_path / "data.csv")
	conditions = (_condition(dataset_path),)
	attempts = _attempts_for_conditions(conditions)
	destination = tmp_path / "research-output"
	write_batch_results(
		conditions,
		attempts,
		destination,
	)
	unrelated_file = destination / "keep.txt"
	unrelated_file.write_text("preserve", encoding="utf-8")
	original_attempts = (destination / "attempts.json").read_text(encoding="utf-8")

	with pytest.raises(FileExistsError, match="already exists"):
		write_batch_results(
			conditions,
			attempts,
			destination,
		)
	assert (destination / "attempts.json").read_text(encoding="utf-8") == original_attempts

	monkeypatch.setattr(
		runner_module,
		"_utc_timestamp",
		lambda: "2026-10-30T00:00:00+00:00",
	)
	with pytest.raises(ValueError, match="cannot be overwritten"):
		write_batch_results(
			conditions,
			attempts,
			destination,
			overwrite=True,
		)
	assert unrelated_file.read_text(encoding="utf-8") == "preserve"


def _write_cli_config(
	path: Path,
	*,
	output_dir: str = "cli-study",
	target_column: str = "target",
	repetitions: int = 2,
) -> Path:
	dataset_path = _dataset_file(path.parent / "dataset.csv")
	document = {
		"study_id": "cli-study",
		"output_dir": output_dir,
		"datasets": [
			{"path": dataset_path.name, "target_column": target_column}
		],
		"modes": ["contribution", "baseline"],
		"seeds": [43, 42],
		"requested_budgets": [20, 10],
		"repetitions": repetitions,
	}
	path.write_text(json.dumps(document), encoding="utf-8")
	return path


def test_json_configuration_loads_and_expands_deterministically(
	tmp_path: Path,
) -> None:
	config_path = _write_cli_config(tmp_path / "config.json")

	first = research_cli.load_experiment_config(config_path)
	second = research_cli.load_experiment_config(config_path)

	assert first == second
	assert first.output_dir == tmp_path / "cli-study"
	assert len(first.conditions) == 16
	assert first.conditions[0].mode == "baseline"
	assert first.conditions[0].seed == 42
	assert first.conditions[0].time_budget == 10
	assert first.conditions[0].replicate_id == "replicate-001"


def test_cli_accepts_a_short_output_directory_alias(tmp_path: Path) -> None:
	config_path = _write_cli_config(
		tmp_path / "config.json",
		output_dir="iris_mlflow_v1",
	)

	configuration = research_cli.load_experiment_config(config_path)
	validated_path = runner_module.validate_output_directory(
		configuration.output_dir,
		study_id=configuration.study_id,
	)

	assert configuration.study_id == "cli-study"
	assert configuration.output_dir == tmp_path / "iris_mlflow_v1"
	assert validated_path == tmp_path / "iris_mlflow_v1"


def test_cli_invalid_configuration_exits_nonzero_before_execution(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	config_path = _write_cli_config(
		tmp_path / "config.json",
		target_column="missing",
	)
	monkeypatch.setattr(
		research_cli,
		"run_conditions",
		lambda *args, **kwargs: pytest.fail(
			"Invalid configuration must not execute"
		),
	)

	assert research_cli.main(["--config", str(config_path)]) == 2
	assert "configuration error" in capsys.readouterr().err


def test_cli_success_persists_mocked_attempts_without_training(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	config_path = _write_cli_config(
		tmp_path / "config.json",
		repetitions=1,
	)
	configuration = research_cli.load_experiment_config(config_path)
	conditions = configuration.conditions
	expected_attempts = _attempts_for_conditions(
		conditions,
		tuple("success" for _ in conditions),
	)
	calls: list[tuple[tuple[ExperimentCondition, ...], dict[str, Any]]] = []
	monkeypatch.setattr(
		research_cli,
		"run_conditions",
		lambda items, **kwargs: (
			calls.append((tuple(items), kwargs)) or expected_attempts
		),
	)

	assert research_cli.main(["--config", str(config_path)]) == 0
	assert calls == [
		(
			conditions,
			{"output_dir": tmp_path / "cli-study", "resume": False},
		)
	]
	assert "attempted=8 succeeded=8 failed=0" in capsys.readouterr().out


def test_cli_executes_a_configured_output_directory_alias(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	config_path = _write_cli_config(
		tmp_path / "config.json",
		output_dir="iris_mlflow_v1",
		repetitions=1,
	)
	configuration = research_cli.load_experiment_config(config_path)
	expected_attempts = _attempts_for_conditions(
		configuration.conditions,
		tuple("success" for _ in configuration.conditions),
	)
	calls: list[tuple[tuple[ExperimentCondition, ...], dict[str, Any]]] = []
	monkeypatch.setattr(
		research_cli,
		"run_conditions",
		lambda items, **kwargs: (
			calls.append((tuple(items), kwargs)) or expected_attempts
		),
	)

	assert research_cli.main(["--config", str(config_path)]) == 0
	assert calls == [
		(
			configuration.conditions,
			{"output_dir": tmp_path / "iris_mlflow_v1", "resume": False},
		)
	]
	assert "attempted=8 succeeded=8 failed=0" in capsys.readouterr().out


def test_cli_persists_failed_attempt_and_exits_nonzero(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	config_path = _write_cli_config(
		tmp_path / "config.json",
		repetitions=1,
	)
	configuration = research_cli.load_experiment_config(config_path)
	expected_attempts = _attempts_for_conditions(
		configuration.conditions,
		("failure",) + ("success",) * 7,
	)
	monkeypatch.setattr(
		research_cli,
		"run_conditions",
		lambda items, **kwargs: expected_attempts,
	)

	assert research_cli.main(["--config", str(config_path)]) == 1


def test_importing_cli_does_not_start_training(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	calls: list[str] = []
	monkeypatch.setattr(
		research_cli,
		"run_conditions",
		lambda conditions: calls.append("run"),
	)
	importlib.reload(research_cli)
	assert calls == []
