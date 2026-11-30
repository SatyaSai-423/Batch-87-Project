"""Focused tests for isolated, durable research persistence."""

import json
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
from typing import Any

import mlflow
import pandas as pd
import pytest

import automl.database as database_module
import automl.mlflow_tracker as mlflow_tracker
import automl.research.runner as runner_module
import automl.trainer as trainer_module
from automl.research.runner import (
	ExperimentCondition,
	ResearchStudyReservation,
	run_condition,
	run_conditions,
	validate_output_directory,
)
from automl.research_context import ResearchExecutionContext
from automl.telemetry import RunTelemetry
from automl.trainer import AutoMLTrainer


@pytest.fixture(autouse=True)
def _use_temporary_research_root(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(runner_module, "RESEARCH_OUTPUT_ROOT", tmp_path)


def _dataset(path: Path) -> Path:
	pd.DataFrame(
		{"feature": list(range(20)), "target": [0, 1] * 10}
	).to_csv(path, index=False)
	return path


def _condition(
	path: Path,
	*,
	study_id: str = "isolation-study",
	condition_id: str = "condition-000001",
	mode: str = "baseline",
) -> ExperimentCondition:
	return ExperimentCondition(
		study_id=study_id,
		condition_id=condition_id,
		dataset_path=path,
		dataset_name=path.stem,
		target_column="target",
		mode=mode,
		seed=42,
		time_budget=10,
		replicate_id="replicate-001",
	)


def test_unreserved_research_context_is_rejected(tmp_path: Path) -> None:
	context = _context(tmp_path)

	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		context.assert_active()


def test_unreserved_research_context_cannot_start_training(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	effects: list[str] = []

	def unexpected_effect(name: str):
		def fail(*args: Any, **kwargs: Any) -> None:
			effects.append(name)
			raise AssertionError(f"Unexpected {name} before authorization")

		return fail

	context = _context(tmp_path)
	trainer = AutoMLTrainer(
		pd.DataFrame({"feature": [1, 2], "target": [0, 1]}),
		target_column="target",
		research_context=context,
		algorithm_mode="baseline",
	)
	monkeypatch.setattr(
		trainer_module,
		"RunTelemetryCollector",
		unexpected_effect("telemetry initialization"),
	)
	monkeypatch.setattr(
		trainer,
		"_split_data",
		unexpected_effect("dataset processing"),
	)
	monkeypatch.setattr(
		trainer_module,
		"AutoML",
		unexpected_effect("model training"),
	)
	monkeypatch.setattr(
		trainer,
		"_train_workflow",
		unexpected_effect("training workflow"),
	)

	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		trainer.train()

	assert effects == []


def test_unreserved_research_context_cannot_write_reports(
	tmp_path: Path,
) -> None:
	context = _context(tmp_path)
	trainer = AutoMLTrainer(
		pd.DataFrame({"feature": [1, 2], "target": [0, 1]}),
		target_column="target",
		research_context=context,
	)

	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		trainer._write_reports(_trainer_result(), "condition-1-attempt-1", "now")

	assert not context.condition_output_dir.exists()
	assert not context.reports_dir.exists()


def _trainer_result() -> dict[str, Any]:
	telemetry = RunTelemetry()
	carbon = {
		"carbon_gco2e": None,
		"carbon_status": "unavailable",
		"carbon_intensity_value": None,
		"carbon_intensity_unit": None,
		"carbon_intensity_source": None,
		"calculation_method": "unavailable",
		"energy_status": "unavailable",
		"energy_source": "none",
		"unavailable_reason": "not measured",
	}
	return {
		"task_type": "classification",
		"requested_task_type": "auto",
		"resolved_task_type": "classification",
		"preprocessing_fit_scope": "train_only",
		"validation_metric": "accuracy",
		"validation_score": 0.8,
		"final_refit_validation_score": 0.8,
		"test_metric": "accuracy",
		"test_score": 0.8,
		"final_model_name": "DummyClassifier",
		"flaml_selected_model_family": "dummy",
		"final_model_family": "dummy",
		"final_model_source": "flaml",
		"final_selection_method": "flaml",
		"pareto_selected_trial": None,
		"pareto_selected_fidelity": None,
		"optuna_best_score": None,
		"optuna_status": "disabled_by_configuration",
		"optuna_n_trials": 0,
		"optuna_trial_limit": 0,
		"optuna_stop_reason": "disabled_by_configuration",
		"optuna_time": 0.0,
		"search_time": 0.1,
		"flaml_search_time": 0.1,
		"training_time": 0.2,
		"training_compute_time": 0.2,
		"final_training_time": 0.1,
		"final_training_reserve_seconds": 0.0,
		"end_to_end_elapsed_time": 0.2,
		"budget_status": "within_budget",
		"budget_exceeded": False,
		"budget_exceeded_reason": None,
		"optuna_budget_status": "not_applicable",
		"optuna_budget_exceeded_reason": None,
		"cpu_usage": 1.0,
		"ram_usage": 2.0,
		"resource_telemetry": telemetry,
		"carbon": {"run_level": carbon},
		"best_model_name": "DummyClassifier",
		"score": 0.8,
		"metric_used": "accuracy",
		"train_samples": 16,
		"validation_samples": 2,
		"test_samples": 2,
		"time_budget": 10,
		"random_seed": 42,
	}


def _context(root: Path) -> ResearchExecutionContext:
	study_dir = root / "research-study"
	attempt_dir = (
		study_dir / "conditions" / "condition-1" / "attempts" / "attempt-1"
	)
	return ResearchExecutionContext(
		study_id="research-study",
		condition_id="condition-1",
		attempt_id="attempt-1",
		method="baseline",
		study_output_dir=study_dir,
		condition_output_dir=attempt_dir,
		tracking_uri=str((attempt_dir / "mf").resolve()),
		experiment_name="BudgetAwareAutoML-research-study",
	)


def test_research_context_authorizes_unique_mf_directory_per_attempt(
	tmp_path: Path,
) -> None:
	first = _context(tmp_path)
	second_attempt_dir = first.condition_output_dir.parent / "attempt-2"
	second = ResearchExecutionContext(
		study_id=first.study_id,
		condition_id=first.condition_id,
		attempt_id="attempt-2",
		method=first.method,
		study_output_dir=first.study_output_dir,
		condition_output_dir=second_attempt_dir,
		tracking_uri=str((second_attempt_dir / "mf").resolve()),
		experiment_name=first.experiment_name,
	)

	assert Path(first.tracking_uri) == first.condition_output_dir / "mf"
	assert Path(second.tracking_uri) == second_attempt_dir / "mf"
	assert first.tracking_uri != second.tracking_uri
	with pytest.raises(ValueError, match="isolated mf directory"):
		ResearchExecutionContext(
			study_id=first.study_id,
			condition_id=first.condition_id,
			attempt_id=first.attempt_id,
			method=first.method,
			study_output_dir=first.study_output_dir,
			condition_output_dir=first.condition_output_dir,
			tracking_uri=str((first.condition_output_dir / "mlflow").resolve()),
			experiment_name=first.experiment_name,
		)


def _hold_reservation_in_process(
	output_dir: str,
	study_id: str,
	research_root: str,
	ready: Any,
	release: Any,
	result_queue: Any,
) -> None:
	runner_module.RESEARCH_OUTPUT_ROOT = Path(research_root)
	try:
		with ResearchStudyReservation(
			output_dir,
			study_id=study_id,
		):
			result_queue.put(("acquired", ""))
			ready.set()
			release.wait(30)
	except Exception as error:
		result_queue.put(("failed", f"{type(error).__name__}: {error}"))
		ready.set()


def _try_reservation_in_process(
	output_dir: str,
	study_id: str,
	research_root: str,
	result_queue: Any,
) -> None:
	runner_module.RESEARCH_OUTPUT_ROOT = Path(research_root)
	try:
		with ResearchStudyReservation(
			output_dir,
			study_id=study_id,
		):
			result_queue.put(("acquired", ""))
	except Exception as error:
		result_queue.put(("failed", f"{type(error).__name__}: {error}"))


@pytest.mark.parametrize(
	("mode", "report_heading"),
	[("baseline", "Baseline"), ("contribution", "Proposed")],
)
def test_research_trainer_uses_only_study_specific_persistence(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	mode: str,
	report_heading: str,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	shared_reports = tmp_path / "shared-reports"
	shared_reports.mkdir()
	metrics = shared_reports / "baseline_metrics.md"
	split = shared_reports / "dataset_split.md"
	csv_log = shared_reports / "experiment_log.csv"
	metrics.write_text("preserve metrics", encoding="utf-8")
	split.write_text("preserve split", encoding="utf-8")
	csv_log.write_text("preserve csv", encoding="utf-8")
	database_calls: list[str] = []
	mlflow_calls: list[dict[str, Any]] = []

	monkeypatch.setattr(AutoMLTrainer, "REPORTS_DIRECTORY", shared_reports)

	class FakeTelemetryCollector:
		def start(self) -> None:
			pass

		def stop(self) -> trainer_module.RunTelemetry:
			return trainer_module.RunTelemetry.unavailable()

	def fake_train_workflow(
		self: AutoMLTrainer,
		*args: Any,
		**kwargs: Any,
	) -> dict[str, Any]:
		assert self.research_context is not None
		self.research_context.assert_active()
		return _trainer_result()

	monkeypatch.setattr(
		trainer_module,
		"RunTelemetryCollector",
		FakeTelemetryCollector,
	)
	monkeypatch.setattr(
		AutoMLTrainer,
		"_train_workflow",
		fake_train_workflow,
	)
	monkeypatch.setattr(
		trainer_module,
		"next_experiment_id",
		lambda: pytest.fail("Research execution must not allocate an application ID"),
	)
	monkeypatch.setattr(
		trainer_module,
		"save_experiment",
		lambda *args, **kwargs: database_calls.append("save"),
	)
	monkeypatch.setattr(
		trainer_module,
		"log_mlflow_run",
		lambda **kwargs: mlflow_calls.append(kwargs)
		or {
			"experiment_id": "study-mlflow-experiment",
			"run_id": "study-mlflow-run",
			"end_to_end_elapsed_time": 0.1,
		},
	)
	monkeypatch.setattr(
		trainer_module,
		"build_comparison_payload",
		lambda result: {},
	)
	condition = _condition(
		data_path,
		study_id="research-study",
		condition_id="condition-1",
		mode=mode,
	)
	attempt = run_condition(
		condition,
		output_dir=tmp_path / "research-study",
		trainer_factory=AutoMLTrainer,
	)
	assert attempt.status == "success"
	result = attempt.trainer_result
	assert result is not None
	context = mlflow_calls[0]["research_context"]
	assert isinstance(context, ResearchExecutionContext)

	assert metrics.read_text(encoding="utf-8") == "preserve metrics"
	assert split.read_text(encoding="utf-8") == "preserve split"
	assert csv_log.read_text(encoding="utf-8") == "preserve csv"
	assert not database_calls
	assert result["experiment_id"] == f"condition-1-{attempt.attempt_id}"
	assert result["mlflow_run_id"] == "study-mlflow-run"
	assert mlflow_calls[0]["research_context"] is context
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		context.assert_active()
	research_root = context.condition_output_dir
	assert (research_root / "result.json").is_file()
	assert (research_root / "reports" / "metrics.md").is_file()
	assert (research_root / "reports" / "split.md").is_file()
	metrics_report = (
		research_root / "reports" / "metrics.md"
	).read_text(encoding="utf-8")
	assert f"# BudgetAwareAutoML {report_heading} Metrics" in metrics_report
	end_to_end_line = next(
		line for line in metrics_report.splitlines()
		if line.startswith("| End-to-end time (seconds) |")
	)
	assert f"| {result['end_to_end_elapsed_time']} |" in end_to_end_line
	manifest = json.loads(
		(tmp_path / "research-study" / "experiment_manifest.json").read_text(
			encoding="utf-8"
		)
	)
	assert manifest["conditions"][0]["task_type"] == "classification"
	result_document = json.loads(
		(research_root / "result.json").read_text(encoding="utf-8")
	)
	assert result_document["result"]["mlflow_run_id"] == "study-mlflow-run"
	assert (
		result_document["result"]["flaml_selected_model_family"] == "dummy"
	)


def test_normal_trainer_train_does_not_require_research_context(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	class FakeTelemetryCollector:
		def start(self) -> None:
			pass

		def stop(self) -> trainer_module.RunTelemetry:
			return trainer_module.RunTelemetry.unavailable()

	workflow_calls: list[bool] = []

	def fake_train_workflow(
		self: AutoMLTrainer,
		*args: Any,
		**kwargs: Any,
	) -> dict[str, Any]:
		workflow_calls.append(self.research_context is None)
		return _trainer_result()

	monkeypatch.setattr(
		trainer_module,
		"RunTelemetryCollector",
		FakeTelemetryCollector,
	)
	monkeypatch.setattr(
		AutoMLTrainer,
		"_train_workflow",
		fake_train_workflow,
	)
	monkeypatch.setattr(trainer_module, "build_comparison_payload", lambda result: {})

	result = AutoMLTrainer(
		pd.DataFrame({"feature": [1, 2], "target": [0, 1]}),
		target_column="target",
		algorithm_mode="baseline",
	).train()

	assert workflow_calls == [True]
	assert result["score"] == 0.8


def test_research_context_is_deactivated_after_persistence_failure(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	contexts: list[ResearchExecutionContext | None] = []
	monkeypatch.setattr(
		AutoMLTrainer,
		"train",
		lambda self: _trainer_result(),
	)
	monkeypatch.setattr(
		trainer_module,
		"build_comparison_payload",
		lambda result: {},
	)

	class ContextRecordingTrainer(AutoMLTrainer):
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			super().__init__(data, **kwargs)
			contexts.append(self.research_context)

	def fail_persistence(self, *args: Any, **kwargs: Any) -> None:
		assert self.research_context is not None
		self.research_context.assert_active()
		raise RuntimeError("controlled persistence failure")

	monkeypatch.setattr(
		trainer_module.ExperimentLogger,
		"log_experiment",
		fail_persistence,
	)
	attempt = run_condition(
		_condition(
			data_path,
			study_id="persistence-failure-study",
			condition_id="condition-1",
		),
		output_dir=tmp_path / "persistence-failure-study",
		trainer_factory=ContextRecordingTrainer,
	)

	assert attempt.status == "failure"
	assert attempt.failure_type == "RuntimeError"
	assert attempt.failure_reason == "controlled persistence failure"
	context = contexts[0]
	assert context is not None
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		context.assert_active()
	journal = json.loads(
		(
			tmp_path
			/ "persistence-failure-study"
			/ "attempts.json"
		).read_text(encoding="utf-8")
	)
	assert journal["attempts"][0]["status"] == "Failed"


def test_normal_trainer_keeps_application_persistence(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	data = pd.read_csv(_dataset(tmp_path / "dataset.csv"))
	reports = tmp_path / "reports"
	csv_log = tmp_path / "experiment_log.csv"
	calls: list[str] = []

	monkeypatch.setattr(AutoMLTrainer, "REPORTS_DIRECTORY", reports)
	monkeypatch.setattr(AutoMLTrainer, "train", lambda self: _trainer_result())
	monkeypatch.setattr(
		trainer_module,
		"next_experiment_id",
		lambda: "EXP-0042",
	)
	monkeypatch.setattr(
		trainer_module.ExperimentLogger,
		"DEFAULT_LOG_PATH",
		csv_log,
	)
	monkeypatch.setattr(
		trainer_module,
		"save_experiment",
		lambda record: calls.append(record["experiment_id"]) or True,
	)
	monkeypatch.setattr(
		trainer_module,
		"log_mlflow_run",
		lambda **kwargs: {"run_id": "normal-mlflow-run"},
	)
	monkeypatch.setattr(trainer_module, "build_comparison_payload", lambda result: {})

	result = AutoMLTrainer(data, target_column="target").run()

	assert result["experiment_id"] == "EXP-0042"
	assert calls == ["EXP-0042"]
	assert csv_log.is_file()
	assert (reports / "baseline_metrics.md").is_file()
	assert (reports / "dataset_split.md").is_file()


def test_research_mlflow_uses_context_uri_and_restores_global_uri(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	fake_mlflow = SimpleNamespace(uri="file:///normal-application-mlruns")
	fake_mlflow.tracking = SimpleNamespace(
		fluent=SimpleNamespace(_active_experiment_id="application-experiment")
	)
	fake_mlflow.get_tracking_uri = lambda: fake_mlflow.uri
	fake_mlflow.set_tracking_uri = lambda value: setattr(fake_mlflow, "uri", value)
	monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
	captured: dict[str, Any] = {}

	def fake_impl(**kwargs: Any) -> dict[str, str]:
		captured.update(kwargs)
		fake_mlflow.tracking.fluent._active_experiment_id = "research-experiment"
		return {"run_id": "run-1"}

	monkeypatch.setattr(mlflow_tracker, "_log_mlflow_run_impl", fake_impl)
	contexts: list[ResearchExecutionContext] = []
	tracking_results: list[dict[str, Any]] = []

	class TrackingTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			self.context = kwargs["research_context"]
			self.context.assert_active()
			contexts.append(self.context)

		def run(self) -> dict[str, Any]:
			self.context.assert_active()
			tracking_results.append(
				mlflow_tracker.log_mlflow_run(
					dataset_name="dataset",
					target_column="target",
					result={"task_type": "classification"},
					experiment_id="condition-attempt",
					timestamp="now",
					random_seed=42,
					time_budget=10,
					research_context=self.context,
				)
			)
			return {"status": "tracked"}

	attempt = run_condition(
		_condition(
			data_path,
			study_id="mlflow-study",
			condition_id="condition-1",
		),
		output_dir=tmp_path / "mlflow-study",
		trainer_factory=TrackingTrainer,
	)

	assert attempt.status == "success"
	assert tracking_results == [{"run_id": "run-1"}]
	context = contexts[0]
	assert captured["mlflow_config"].experiment_name == context.experiment_name
	assert captured["mlflow_config"].tracking_uri == context.tracking_uri
	assert fake_mlflow.uri == "file:///normal-application-mlruns"
	assert (
		fake_mlflow.tracking.fluent._active_experiment_id
		== "application-experiment"
	)
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		context.assert_active()
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		mlflow_tracker.log_mlflow_run(
			dataset_name="dataset",
			target_column="target",
			result={"task_type": "classification"},
			experiment_id="condition-attempt",
			timestamp="now",
			random_seed=42,
			time_budget=10,
			research_context=context,
		)


@pytest.mark.parametrize("fail_manifest", [False, True])
def test_research_mlflow_persists_results_and_tracks_failures(
	tmp_path: Path,
	request: pytest.FixtureRequest,
	monkeypatch: pytest.MonkeyPatch,
	fail_manifest: bool,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	study_id = "mlflow-path-study"
	condition_id = "condition-000001"
	temp_root = tempfile.TemporaryDirectory(
		prefix="mlf-",
		dir=tmp_path.parent.parent,
	)
	request.addfinalizer(temp_root.cleanup)
	root_seed = Path(temp_root.name).resolve()
	predicted_input_path = (
		root_seed
		/ "r"
		/ study_id
		/ "conditions"
		/ condition_id
		/ "attempts"
		/ ("a" * 32)
		/ "mf"
		/ ("0" * 18)
		/ ("0" * 32)
		/ "inputs"
		/ ("0" * 32)
	)
	padding_length = (
		mlflow_tracker.WINDOWS_MAX_DIRECTORY_PATH_LENGTH
		- 2
		- len(str(predicted_input_path))
		+ 1
	)
	assert 1 <= padding_length <= 255
	output_root = root_seed / ("r" * padding_length)
	monkeypatch.setattr(runner_module, "RESEARCH_OUTPUT_ROOT", output_root)
	output_dir = output_root / study_id
	long_parameter = (
		"carbon_flaml_aggregate_search_"
		"carbon_intensity_gco2e_per_kwh"
	)
	if fail_manifest:
		original_log_dict = mlflow.log_dict

		def fail_manifest_logging(
			value: Any,
			artifact_file: str,
			**kwargs: Any,
		) -> None:
			if artifact_file == "research/run_manifest.json":
				raise RuntimeError("manifest artifact unavailable")
			original_log_dict(value, artifact_file, **kwargs)

		monkeypatch.setattr(mlflow, "log_dict", fail_manifest_logging)

	class TrackingTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			self.data = data
			self.kwargs = kwargs
			self.context = kwargs["research_context"]

		def run(self) -> dict[str, Any]:
			self.context.assert_active()
			report = self.context.reports_dir / "metrics.md"
			report.parent.mkdir(parents=True, exist_ok=True)
			report.write_text("isolated metrics report", encoding="utf-8")
			result = {
				"task_type": "classification",
				"requested_task_type": "auto",
				"resolved_task_type": "classification",
				"best_model_name": "fake_model",
				"final_model_name": "fake_model",
				"flaml_selected_model_family": "random_forest",
				"final_model_family": "lightgbm",
				"final_model_source": "optuna",
				"score": 0.8,
				"validation_score": 0.8,
				"test_score": 0.8,
				"metric_used": "accuracy",
				"search_time": 1.0,
				"training_time": 1.0,
				"training_compute_time": 1.0,
				"cpu_usage": 10.0,
				"ram_usage": 20.0,
				"training_mode": "contribution",
				"optuna_enabled": True,
				"optuna_status": "completed",
				"optuna_n_trials": 1,
				"optuna_completed_trials": 1,
				"optuna_pruned_trials": 0,
				"optuna_failed_trials": 0,
				"optuna_best_score": 0.8,
				"optuna_best_params": {},
				"optuna_trials": [
					{"trial_number": 0, "status": "completed", "stage_history": []}
				],
				"carbon": {
					"flaml_aggregate_search": {
						"carbon_status": "calculated",
						"carbon_unit": "gCO2e",
						"carbon_intensity_value": 400.0,
						"carbon_intensity_unit": "gCO2e/kWh",
						"carbon_intensity_gco2e_per_kwh": 400.0,
						"carbon_intensity_source": "test factor",
						"carbon_gco2e": 0.15,
						"energy_status": "measured",
						"energy_source": "test meter",
						"energy_scope": "aggregate search",
						"calculation_method": "energy times carbon intensity",
					}
				},
			}
			tracking = mlflow_tracker.log_mlflow_run(
				dataset_name=self.kwargs["dataset_name"],
				target_column=self.kwargs["target_column"],
				result=result,
				experiment_id=(
					f"{self.context.condition_id}-{self.context.attempt_id}"
				),
				timestamp="2026-10-29T10:00:00+05:30",
				random_seed=self.kwargs["random_seed"],
				time_budget=self.kwargs["time_budget"],
				training_data=self.data,
				dataset_source=self.kwargs["dataset_source"],
				artifacts=(report,),
				research_context=self.context,
			)
			return {"task_type": "classification", "mlflow_tracking": tracking}

	attempt = run_condition(
		_condition(
			data_path,
			study_id=study_id,
			condition_id=condition_id,
			mode="contribution",
		),
		output_dir=output_dir,
		trainer_factory=TrackingTrainer,
	)

	assert attempt.status == "success"
	assert attempt.trainer_result is not None
	tracking = attempt.trainer_result["mlflow_tracking"]
	tracking_dir = (
		output_dir
		/ "conditions"
		/ condition_id
		/ "attempts"
		/ attempt.attempt_id
		/ "mf"
	)
	client = mlflow.tracking.MlflowClient(
		tracking_uri=tracking_dir.resolve().as_uri()
	)
	if fail_manifest:
		assert tracking is None
		experiment = client.get_experiment_by_name(
			f"BudgetAwareAutoML-{study_id}"
		)
		assert experiment is not None
		runs = client.search_runs([experiment.experiment_id])
		assert len(runs) == 1
		run_id = str(runs[0].info.run_id)
		assert client.get_run(run_id).info.status == "FAILED"
		journal = json.loads(
			(output_dir / "attempts.json").read_text(encoding="utf-8")
		)
		assert journal["attempts"][0]["status"] == "Completed"
		result_document = json.loads(
			(
				output_dir
				/ "conditions"
				/ condition_id
				/ "attempts"
				/ attempt.attempt_id
				/ "result.json"
			).read_text(encoding="utf-8")
		)
		assert result_document["result"]["mlflow_tracking"] is None
		assert (
			output_dir
			/ "conditions"
			/ condition_id
			/ "reports"
			/ "metrics.md"
		).read_text(encoding="utf-8") == "isolated metrics report"
		return

	assert tracking is not None
	run = client.get_run(tracking["run_id"])
	assert run.info.status == "FINISHED"
	assert len(run.inputs.dataset_inputs) == 1
	assert run.data.metrics["accuracy"] == pytest.approx(0.8)
	assert run.data.metrics["carbon_flaml_aggregate_search_gco2e"] == pytest.approx(
		0.15
	)
	assert run.data.params["flaml_selected_model_family"] == "random_forest"
	assert run.data.params["final_model_family"] == "lightgbm"
	assert run.data.tags["study_id"] == study_id
	assert run.data.tags["condition_id"] == condition_id
	assert run.data.tags["attempt_id"] == attempt.attempt_id
	if os.name == "nt":
		aliases_path = client.download_artifacts(
			tracking["run_id"],
			"research/parameter_key_map.json",
		)
		aliases = json.loads(Path(aliases_path).read_text(encoding="utf-8"))
		alias = next(
			key for key, original in aliases.items()
			if original == long_parameter
		)
		assert run.data.params[alias] == "400.0"
		parameter_path = (
			tracking_dir
			/ run.info.experiment_id
			/ run.info.run_id
			/ "params"
			/ alias
		)
		assert len(str(parameter_path)) < 260
	else:
		assert run.data.params[long_parameter] == "400.0"
	manifest_path = client.download_artifacts(
		tracking["run_id"],
		"research/run_manifest.json",
	)
	manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
	assert (
		manifest["selection"]["flaml_selected_model_family"]
		== "random_forest"
	)
	assert manifest["selection"]["selected_model_family"] == "lightgbm"
	artifact_paths = {
		artifact.path for artifact in client.list_artifacts(tracking["run_id"])
	}
	assert {"reports", "optuna", "model", "research"}.issubset(artifact_paths)
	for artifact_path in (
		"optuna/trial_history.json",
		"optuna/multifidelity_trial_history.json",
	):
		history_path = client.download_artifacts(
			tracking["run_id"],
			artifact_path,
		)
		assert json.loads(
			Path(history_path).read_text(encoding="utf-8")
		) == [
			{"trial_number": 0, "status": "completed", "stage_history": []}
		]
	if os.name == "nt":
		run_store_path = (
			tracking_dir / run.info.experiment_id / run.info.run_id
		)
		dataset_store_path = next((run_store_path / "inputs").iterdir())
		assert len(str(dataset_store_path)) < (
			mlflow_tracker.WINDOWS_MAX_DIRECTORY_PATH_LENGTH
		)
		legacy_dataset_path = (
			tracking_dir.parent
			/ "mlflow"
			/ run.info.experiment_id
			/ run.info.run_id
			/ "inputs"
			/ dataset_store_path.name
		)
		assert len(str(legacy_dataset_path)) >= (
			mlflow_tracker.WINDOWS_MAX_DIRECTORY_PATH_LENGTH
		)
		for artifact_name in (
			"trial_history.json",
			"multifidelity_trial_history.json",
		):
			artifact_store_path = (
				run_store_path / "artifacts" / "optuna" / artifact_name
			)
			assert len(str(artifact_store_path)) < (
				mlflow_tracker.WINDOWS_MAX_PATH_LENGTH
			)
	assert (
		output_dir
		/ "conditions"
		/ condition_id
		/ "attempts"
		/ attempt.attempt_id
		/ "result.json"
	).is_file()


@pytest.mark.skipif(os.name != "nt", reason="Windows FileStore path limit")
@pytest.mark.parametrize(
	("dataset_input", "optuna_artifacts"),
	[(True, False), (False, True)],
)
def test_windows_path_guard_rejects_long_file_store_paths(
	tmp_path: Path,
	dataset_input: bool,
	optuna_artifacts: bool,
) -> None:
	tracking_root = tmp_path / ("r" * 120)
	with pytest.raises(ValueError, match="supported Windows path limit"):
		mlflow_tracker._validate_windows_mlflow_paths(
			tracking_root,
			"1",
			dataset_input=dataset_input,
			optuna_artifacts=optuna_artifacts,
		)


def test_tracker_calls_serialize_application_and_research_uri_changes(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	fake_mlflow = SimpleNamespace(uri="file:///initial-tracking")
	fake_mlflow.tracking = SimpleNamespace(
		fluent=SimpleNamespace(_active_experiment_id=None)
	)
	fake_mlflow.get_tracking_uri = lambda: fake_mlflow.uri
	fake_mlflow.set_tracking_uri = lambda value: setattr(fake_mlflow, "uri", value)
	monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
	monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///application-tracking")
	monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "Application")

	research_entered = threading.Event()
	release_research = threading.Event()
	application_entered = threading.Event()
	observed: list[tuple[str, str]] = []
	errors: list[BaseException] = []

	def fake_impl(**kwargs: Any) -> dict[str, str]:
		is_research = kwargs["research_context"] is not None
		label = "research" if is_research else "application"
		observed.append((label, fake_mlflow.uri))
		if is_research:
			research_entered.set()
			if not release_research.wait(5):
				raise TimeoutError("research tracker test was not released")
		else:
			application_entered.set()
		return {"run_id": label}

	monkeypatch.setattr(mlflow_tracker, "_log_mlflow_run_impl", fake_impl)

	def track(research_context: ResearchExecutionContext | None) -> None:
		try:
			mlflow_tracker.log_mlflow_run(
				dataset_name="dataset",
				target_column="target",
				result={"task_type": "classification"},
				experiment_id="condition-attempt",
				timestamp="now",
				random_seed=42,
				time_budget=10,
				research_context=research_context,
			)
		except BaseException as error:
			errors.append(error)

	contexts: list[ResearchExecutionContext] = []
	thread_state: dict[str, bool] = {}

	class ConcurrentTrackerTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			self.context = kwargs["research_context"]
			self.context.assert_active()
			contexts.append(self.context)

		def run(self) -> dict[str, bool]:
			self.context.assert_active()
			research_thread = threading.Thread(
				target=track,
				args=(self.context,),
			)
			application_thread = threading.Thread(
				target=track,
				args=(None,),
			)
			research_thread.start()
			thread_state["research_entered"] = research_entered.wait(5)
			application_thread.start()
			thread_state["application_blocked"] = (
				not application_entered.wait(0.1)
			)
			release_research.set()
			research_thread.join(5)
			application_thread.join(5)
			thread_state["research_alive"] = research_thread.is_alive()
			thread_state["application_alive"] = application_thread.is_alive()
			return {"serialized": thread_state["application_blocked"]}

	attempt = run_condition(
		_condition(
			data_path,
			study_id="tracker-concurrency-study",
			condition_id="condition-1",
		),
		output_dir=tmp_path / "tracker-concurrency-study",
		trainer_factory=ConcurrentTrackerTrainer,
	)

	assert attempt.status == "success"
	assert attempt.trainer_result == {"serialized": True}
	assert thread_state["research_entered"] is True
	assert thread_state["research_alive"] is False
	assert thread_state["application_alive"] is False
	assert errors == []
	assert [label for label, _ in observed] == ["research", "application"]
	assert observed[0][1] == str(
		Path(contexts[0].tracking_uri).resolve().as_uri()
	)
	assert observed[1][1] == "file:///application-tracking"
	assert fake_mlflow.uri == "file:///application-tracking"
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		contexts[0].assert_active()


def test_database_rejects_research_history_calls(tmp_path: Path) -> None:
	context = _context(tmp_path)
	with pytest.raises(ValueError, match="must not be inserted"):
		database_module.save_experiment({}, research_context=context)
	with pytest.raises(ValueError, match="condition and attempt"):
		database_module.next_experiment_id(research_context=context)


def test_journal_records_completion_failure_and_retry_with_new_attempt(
	tmp_path: Path,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	condition = _condition(data_path, study_id="retry-study")
	output_dir = tmp_path / "retry-study"

	class FailingTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			pass

		def run(self) -> dict[str, Any]:
			raise RuntimeError("controlled failure")

	failed = run_conditions(
		(condition,),
		trainer_factory=FailingTrainer,
		output_dir=output_dir,
	)
	assert failed[0].status == "failure"
	journal_path = output_dir / "attempts.json"
	first_document = json.loads(journal_path.read_text(encoding="utf-8"))
	first = first_document["attempts"][0]
	assert first["status"] == "Failed"
	assert [state["status"] for state in first["state_history"]] == [
		"Pending",
		"Running",
		"Failed",
	]
	first_attempt_id = first["attempt_id"]

	class SuccessfulTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			self.context = kwargs["research_context"]

		def run(self) -> dict[str, Any]:
			return {"method": self.context.method}

	retried = run_conditions(
		(condition,),
		trainer_factory=SuccessfulTrainer,
		output_dir=output_dir,
		resume=True,
	)
	assert retried[0].status == "success"
	document = json.loads(journal_path.read_text(encoding="utf-8"))
	first_record, second_record = document["attempts"]
	assert first_record["attempt_id"] == first_attempt_id
	assert first_record["status"] == "Failed"
	assert second_record["attempt_id"] != first_attempt_id
	assert second_record["status"] == "Completed"
	assert second_record["result_path"].endswith("result.json")
	assert (output_dir / second_record["result_path"]).is_file()
	assert (
		output_dir
		/ "conditions"
		/ condition.condition_id
		/ "result.json"
	).is_file()
	assert (output_dir / "config.json").is_file()
	assert (output_dir / "logs").is_dir()
	assert json.loads(
		(output_dir / "experiment_manifest.json").read_text(encoding="utf-8")
	)["status"] == "completed"


@pytest.mark.parametrize("change_condition_id", [False, True])
def test_resume_rejects_changed_dataset_identity(
	tmp_path: Path,
	change_condition_id: bool,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	condition = _condition(data_path, study_id="dataset-identity-study")
	output_dir = tmp_path / "dataset-identity-study"

	class FailingTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			pass

		def run(self) -> dict[str, Any]:
			raise RuntimeError("leave study resumable")

	failed = run_conditions(
		(condition,),
		trainer_factory=FailingTrainer,
		output_dir=output_dir,
	)
	assert failed[0].status == "failure"
	journal_path = output_dir / "attempts.json"
	original_journal = journal_path.read_bytes()
	original_config = json.loads(
		(output_dir / "config.json").read_text(encoding="utf-8")
	)
	condition_record = original_config["conditions"][0]
	assert condition_record["dataset_source_identity"] == (
		"path-sha256:"
		+ hashlib.sha256(
			str(data_path.resolve()).encode("utf-8")
		).hexdigest()
	)
	assert condition_record["dataset_content_hash"].startswith("sha256:")

	pd.DataFrame(
		{"feature": list(range(20)), "target": [1, 0] * 10}
	).to_csv(data_path, index=False)
	resume_condition = (
		_condition(
			data_path,
			study_id="dataset-identity-study",
			condition_id="replacement-condition",
		)
		if change_condition_id
		else condition
	)
	with pytest.raises(ValueError, match="Resume configuration"):
		run_conditions(
			(resume_condition,),
			trainer_factory=FailingTrainer,
			output_dir=output_dir,
			resume=True,
		)
	assert journal_path.read_bytes() == original_journal


def test_resume_preserves_completed_condition_attempts(tmp_path: Path) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	conditions = (
		_condition(
			data_path,
			study_id="preserved-completion-study",
			condition_id="condition-completed",
		),
		_condition(
			data_path,
			study_id="preserved-completion-study",
			condition_id="condition-failed",
		),
	)
	output_dir = tmp_path / "short-preserved-study"
	contexts: list[ResearchExecutionContext] = []

	class FirstCompleteThenFail:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			context = kwargs["research_context"]
			self.condition_id = context.condition_id
			contexts.append(context)

		def run(self) -> dict[str, str]:
			if self.condition_id == "condition-failed":
				raise RuntimeError("controlled failure")
			return {"condition_id": self.condition_id}

	initial = run_conditions(
		conditions,
		trainer_factory=FirstCompleteThenFail,
		output_dir=output_dir,
	)
	assert [attempt.status for attempt in initial] == ["success", "failure"]
	assert all(context.study_output_dir == output_dir.resolve() for context in contexts)
	assert all(
		Path(context.tracking_uri)
		== context.condition_output_dir / "mf"
		for context in contexts
	)
	assert json.loads(
		(output_dir / "experiment_manifest.json").read_text(encoding="utf-8")
	)["study_id"] == "preserved-completion-study"
	assert json.loads(
		(output_dir / "attempts.json").read_text(encoding="utf-8")
	)["study_id"] == "preserved-completion-study"
	journal_path = output_dir / "attempts.json"
	initial_records = json.loads(
		journal_path.read_text(encoding="utf-8")
	)["attempts"]
	completed_attempt_id = initial_records[0]["attempt_id"]
	failed_attempt_id = initial_records[1]["attempt_id"]

	executed: list[str] = []

	class RetryOnlyFailed:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			self.condition_id = kwargs["research_context"].condition_id
			executed.append(self.condition_id)

		def run(self) -> dict[str, str]:
			return {"condition_id": self.condition_id}

	retried = run_conditions(
		conditions,
		trainer_factory=RetryOnlyFailed,
		output_dir=output_dir,
		resume=True,
	)
	assert executed == ["condition-failed"]
	assert len(retried) == 1
	records = json.loads(journal_path.read_text(encoding="utf-8"))["attempts"]
	assert records[0]["status"] == "Completed"
	assert records[0]["attempt_id"] == completed_attempt_id
	assert records[1]["status"] == "Failed"
	assert records[1]["attempt_id"] == failed_attempt_id
	assert records[2]["condition_id"] == "condition-failed"
	assert records[2]["status"] == "Completed"
	assert records[2]["attempt_id"] != failed_attempt_id


def test_interrupted_attempt_is_recovered_before_retry(tmp_path: Path) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	condition = _condition(data_path, study_id="interrupted-study")
	output_dir = tmp_path / "interrupted-study"
	contexts: list[ResearchExecutionContext] = []

	class InterruptedTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			context = kwargs["research_context"]
			context.assert_active()
			contexts.append(context)
			self.output_dir = kwargs["research_context"].study_output_dir

		def run(self) -> dict[str, Any]:
			contexts[0].assert_active()
			document = json.loads(
				(self.output_dir / "attempts.json").read_text(encoding="utf-8")
			)
			assert document["attempts"][0]["status"] == "Running"
			raise KeyboardInterrupt

	with pytest.raises(KeyboardInterrupt):
		run_conditions(
			(condition,),
			trainer_factory=InterruptedTrainer,
			output_dir=output_dir,
		)
	with pytest.raises(RuntimeError, match="active reserved and journaled"):
		contexts[0].assert_active()
	interrupted_attempt = json.loads(
		(output_dir / "attempts.json").read_text(encoding="utf-8")
	)["attempts"][0]
	assert interrupted_attempt["status"] == "Running"

	class RecoveryTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			pass

		def run(self) -> dict[str, str]:
			return {"recovered": "yes"}

	run_conditions(
		(condition,),
		trainer_factory=RecoveryTrainer,
		output_dir=output_dir,
		resume=True,
	)
	attempts = json.loads(
		(output_dir / "attempts.json").read_text(encoding="utf-8")
	)["attempts"]
	assert attempts[0]["status"] == "Interrupted"
	assert attempts[0]["state_history"][-1]["status"] == "Interrupted"
	assert attempts[1]["status"] == "Completed"
	assert attempts[0]["attempt_id"] != attempts[1]["attempt_id"]


def test_study_reservation_blocks_concurrent_claims(tmp_path: Path) -> None:
	output_dir = tmp_path / "short-lock-alias"
	first = ResearchStudyReservation(output_dir, study_id="locked-study")
	with first:
		condition_path = _dataset(tmp_path / "dataset.csv")
		condition = _condition(condition_path, study_id="locked-study")
		from automl.research.runner import _initialize_study

		_initialize_study(output_dir, (condition,), resume=False)
		second = ResearchStudyReservation(
			output_dir,
			study_id="locked-study",
			resume=True,
		)
		with pytest.raises(RuntimeError, match="currently holds"):
			second.__enter__()
		other_path_same_id = ResearchStudyReservation(
			tmp_path / "another-parent" / "locked-study",
			study_id="locked-study",
		)
		with pytest.raises(RuntimeError, match="currently holds"):
			other_path_same_id.__enter__()


def _assert_cross_process_reservation(
	root: Path,
	first_output: Path,
	second_output: Path,
	study_id: str,
) -> None:
	context = multiprocessing.get_context("spawn")
	ready = context.Event()
	release = context.Event()
	results = context.Queue()
	first = context.Process(
		target=_hold_reservation_in_process,
		args=(
			str(first_output),
			study_id,
			str(root),
			ready,
			release,
			results,
		),
	)
	first.start()
	assert ready.wait(20), "first process did not finish its reservation attempt"
	assert results.get(timeout=5) == ("acquired", "")

	second = context.Process(
		target=_try_reservation_in_process,
		args=(str(second_output), study_id, str(root), results),
	)
	second.start()
	second.join(20)
	assert not second.is_alive()
	status, message = results.get(timeout=5)
	assert status == "failed"
	assert "reservation" in message.lower() or "currently holds" in message.lower()

	release.set()
	first.join(20)
	assert not first.is_alive()
	assert first.exitcode == 0

	probe = context.Process(
		target=_try_reservation_in_process,
		args=(str(first_output), study_id, str(root), results),
	)
	probe.start()
	probe.join(20)
	assert not probe.is_alive()
	assert results.get(timeout=5) == ("acquired", "")


def test_cross_process_locks_reject_same_study_id_and_same_output_path(
	tmp_path: Path,
) -> None:
	root = tmp_path / "research-root"
	root.mkdir()
	output = root / "shared-study"
	_assert_cross_process_reservation(root, output, output, "shared-study")


def test_cross_process_lock_rejects_same_study_id_at_different_paths(
	tmp_path: Path,
) -> None:
	root = tmp_path / "research-root"
	root.mkdir()
	first_output = root / "shared-study"
	second_output = root / "alternate" / "shared-study"
	_assert_cross_process_reservation(
		root,
		first_output,
		second_output,
		"shared-study",
	)


def test_cross_process_lock_releases_after_process_termination(
	tmp_path: Path,
) -> None:
	context = multiprocessing.get_context("spawn")
	root = tmp_path / "research-root"
	root.mkdir()
	output = root / "terminated-study"
	ready = context.Event()
	release = context.Event()
	results = context.Queue()
	holder = context.Process(
		target=_hold_reservation_in_process,
		args=(
			str(output),
			"terminated-study",
			str(root),
			ready,
			release,
			results,
		),
	)
	holder.start()
	assert ready.wait(20)
	assert results.get(timeout=5) == ("acquired", "")
	holder.terminate()
	holder.join(20)
	assert not holder.is_alive()

	probe = context.Process(
		target=_try_reservation_in_process,
		args=(str(output), "terminated-study", str(root), results),
	)
	probe.start()
	probe.join(20)
	assert not probe.is_alive()
	assert results.get(timeout=5) == ("acquired", "")


def test_research_output_path_must_stay_inside_root(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	root = tmp_path / "research-root"
	root.mkdir()
	monkeypatch.setattr(runner_module, "RESEARCH_OUTPUT_ROOT", root)
	with pytest.raises(ValueError, match="contained within the research root"):
		validate_output_directory(
			tmp_path / "outside" / "study",
			study_id="study",
		)
	with pytest.raises(ValueError, match="traversal components"):
		validate_output_directory(
			root / ".." / "outside" / "study",
			study_id="study",
		)
	with pytest.raises(ValueError, match="traversal components"):
		validate_output_directory(
			root / ".." / "research-root" / "alias",
			study_id="study",
		)

	outside = tmp_path / "outside"
	outside.mkdir()
	link = root / "escape"
	try:
		link.symlink_to(outside, target_is_directory=True)
	except OSError:
		candidate = link / "study"
		original_resolve = Path.resolve

		def resolve_with_symlink_escape(
			path: Path,
			*args: Any,
			**kwargs: Any,
		) -> Path:
			if path == candidate:
				return original_resolve(outside / "study", *args, **kwargs)
			return original_resolve(path, *args, **kwargs)

		monkeypatch.setattr(Path, "resolve", resolve_with_symlink_escape)
	with pytest.raises(ValueError, match="contained within the research root"):
		validate_output_directory(
			link / "study",
			study_id="study",
		)


def test_short_output_directory_alias_is_allowed_but_not_overwritten(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	root = tmp_path / "research-root"
	root.mkdir()
	monkeypatch.setattr(runner_module, "RESEARCH_OUTPUT_ROOT", root)
	output_dir = root / "iris_mlflow_v1"

	assert validate_output_directory(
		output_dir,
		study_id="klcapstone_iris_mlflow_verify_seed42_30s_20261125_v1",
	) == output_dir.resolve()
	assert not output_dir.exists()

	output_dir.mkdir()
	important_file = output_dir / "keep.json"
	important_file.write_text('{"keep": true}', encoding="utf-8")
	with pytest.raises(FileExistsError, match="Research output already exists"):
		validate_output_directory(
			output_dir,
			study_id="klcapstone_iris_mlflow_verify_seed42_30s_20261125_v1",
		)
	assert important_file.read_text(encoding="utf-8") == '{"keep": true}'


@pytest.mark.parametrize(
	("identity_document", "error_message"),
	[
		({"study_id": "different-study"}, "belongs to another study"),
		({}, "incomplete study identity metadata"),
	],
)
def test_aliased_output_resume_requires_matching_study_identity(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	identity_document: dict[str, str],
	error_message: str,
) -> None:
	monkeypatch.setattr(runner_module, "RESEARCH_OUTPUT_ROOT", tmp_path)
	output_dir = tmp_path / "iris_mlflow_v1"
	output_dir.mkdir()
	(output_dir / "config.json").write_text(
		json.dumps(identity_document),
		encoding="utf-8",
	)

	with pytest.raises(ValueError, match=error_message):
		with ResearchStudyReservation(
			output_dir,
			study_id="klcapstone_iris_mlflow_verify_seed42_30s_20261125_v1",
			resume=True,
		):
			pytest.fail("Mismatched alias identity must not be resumed")


def test_completed_and_protected_studies_cannot_be_overwritten(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	completed = tmp_path / "completed-study"
	completed.mkdir()
	(completed / "experiment_manifest.json").write_text(
		json.dumps({"study_id": "completed-study", "status": "completed"}),
		encoding="utf-8",
	)
	with pytest.raises(FileExistsError, match="completed"):
		validate_output_directory(
			completed,
			study_id="completed-study",
			resume=True,
		)
	with pytest.raises(ValueError, match="protected V6"):
		validate_output_directory(
			tmp_path / "phase3_comparison_iris_seed42_30s_v6",
			study_id="phase3_comparison_iris_seed42_30s_v6",
		)
	project_root = Path(__file__).resolve().parents[1]
	v6_dir = (
		project_root
		/ "research_runs"
		/ "phase3_comparison_iris_seed42_30s_v6"
	)
	monkeypatch.setattr(
		runner_module,
		"RESEARCH_OUTPUT_ROOT",
		project_root / "research_runs",
	)
	protected_files = [
		v6_dir / "experiment_manifest.json",
		v6_dir / "attempts.json",
	]
	before = {
		path: hashlib.sha256(path.read_bytes()).hexdigest()
		for path in protected_files
	}
	with pytest.raises(ValueError, match="protected V6"):
		validate_output_directory(
			v6_dir,
			study_id="phase3_comparison_iris_seed42_30s_v6",
		)
	assert before == {
		path: hashlib.sha256(path.read_bytes()).hexdigest()
		for path in protected_files
	}


@pytest.mark.parametrize(
	("mode", "expected_method"),
	[("baseline", "baseline"), ("contribution", "proposed")],
)
def test_baseline_and_proposed_modes_are_independently_executable(
	tmp_path: Path,
	mode: str,
	expected_method: str,
) -> None:
	data_path = _dataset(tmp_path / "dataset.csv")
	condition = _condition(
		data_path,
		study_id=f"{expected_method}-study",
		mode=mode,
	)
	observed: list[tuple[str, str]] = []

	class ContextTrainer:
		def __init__(self, data: pd.DataFrame, **kwargs: Any) -> None:
			context = kwargs["research_context"]
			observed.append((context.method, kwargs["algorithm_mode"]))

		def run(self) -> dict[str, str]:
			return {"status": "mocked"}

	run_conditions(
		(condition,),
		trainer_factory=ContextTrainer,
		output_dir=tmp_path / f"{expected_method}-study",
	)

	assert observed == [
		(
			expected_method,
			expected_method,
		)
	]
