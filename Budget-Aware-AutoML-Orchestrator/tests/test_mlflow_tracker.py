"""Tests for MLflow configuration and training-run tracking."""

import json
import os
from pathlib import Path
from types import SimpleNamespace

import mlflow
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

import automl.mlflow_tracker as mlflow_tracker_module
from automl.dataset_identity import dataset_content_hash
from automl.mlflow_tracker import _run_manifest, has_reproducibility_manifest
from automl.optimizer.core import _fit_candidate
from automl.optimizer.model_families import (
	_create_estimator,
	candidate_early_stopping_fit_configuration,
	estimator_early_stopping_parameters,
)
from automl.research.runner import dataset_content_hash as runner_dataset_content_hash
from automl.research_context import ResearchExecutionContext
import automl.trainer as trainer_module
from automl.mlflow_tracker import (
	MLflowConfig,
	_dataset_content_hash,
	_dataset_filename,
	log_mlflow_run,
)
from automl.trainer import AutoMLTrainer


class _FakeAutoML:
	"""Minimal estimator substitute for testing tracking without FLAML search."""

	best_estimator = "fake_model"
	model = RandomForestClassifier(n_estimators=1)

	def fit(self, x_train, y_train, **kwargs):
		self.task = kwargs["task"]
		return self

	def predict(self, features):
		if self.task == "classification":
			return [0] * len(features)
		return [0.0] * len(features)


class _FakeAutoMLWithModel(_FakeAutoML):
	"""Fake search that also provides a serializable model artifact."""

	def fit(self, x_train, y_train, **kwargs):
		super().fit(x_train, y_train, **kwargs)
		self.model = RandomForestClassifier(n_estimators=1).fit(x_train, y_train)
		return self


@pytest.fixture(autouse=True)
def _isolate_tracking(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tmp_path / "mlruns"))
	monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "BudgetAwareAutoML tests")
	monkeypatch.setenv("OPTUNA_ENABLED", "false")
	monkeypatch.setenv(
		"DATABASE_URL",
		f"sqlite:///{(tmp_path / 'experiments.db').as_posix()}",
	)


def _training_data(task_type: str) -> pd.DataFrame:
	if task_type == "classification":
		return pd.DataFrame({"feature": list(range(20)), "target": [0, 1] * 10})
	return pd.DataFrame({"feature": list(range(20)), "target": [value + 0.5 for value in range(20)]})


def _run_for_task(
	task_type: str,
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	automl_class: type[_FakeAutoML] = _FakeAutoML,
	time_budget: int = 3,
) -> tuple[dict, str]:
	monkeypatch.setattr(trainer_module, "AutoML", automl_class)
	monkeypatch.setattr(AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path / "reports")
	monkeypatch.setattr(
		trainer_module.ExperimentLogger,
		"DEFAULT_LOG_PATH",
		tmp_path / "experiment_log.csv",
	)
	monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 20.0)
	monkeypatch.setattr(
		trainer_module.psutil,
		"virtual_memory",
		lambda: SimpleNamespace(percent=50.0),
	)
	target = "target"
	training_data = _training_data(task_type)
	dataset_source = tmp_path / f"{task_type}_dataset.csv"
	dataset_source.write_text(training_data.to_csv(index=False), encoding="utf-8")
	trainer = AutoMLTrainer(
		training_data,
		target_column=target,
		dataset_name=f"{task_type}_dataset",
		dataset_source=str(dataset_source),
		time_budget=time_budget,
		algorithm_mode="baseline",
	)
	result = trainer.run()

	experiment = mlflow.get_experiment_by_name("BudgetAwareAutoML tests")
	assert experiment is not None
	runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
	assert len(runs) == 1
	tracking = result["mlflow_tracking"]
	assert {
		key: value
		for key, value in tracking.items()
		if key not in {"end_to_end_elapsed_time", "model_artifact_status"}
	} == {
		"experiment_name": experiment.name,
		"experiment_id": experiment.experiment_id,
		"run_id": str(runs.iloc[0]["run_id"]),
		"research_manifest_status": "logged",
		"research_manifest_artifact_path": "research/run_manifest.json",
	}
	assert tracking["model_artifact_status"] in {
		"logged",
		"skipped_budget_reserve",
	}
	assert tracking["end_to_end_elapsed_time"] <= result["end_to_end_elapsed_time"]
	assert has_reproducibility_manifest(tracking)
	return result, str(runs.iloc[0]["run_id"])


def test_mlflow_configuration_uses_defaults_and_environment(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
	monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)

	assert MLflowConfig.from_environment() == MLflowConfig("./mlruns", "BudgetAwareAutoML")

	monkeypatch.setenv("MLFLOW_TRACKING_URI", "file:///tmp/custom-mlruns")
	monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "Custom experiment")

	assert MLflowConfig.from_environment() == MLflowConfig(
		"file:///tmp/custom-mlruns",
		"Custom experiment",
	)


def test_dataset_content_hash_is_deterministic_and_content_sensitive(
	tmp_path: Path,
) -> None:
	source = tmp_path / "source.csv"
	source.write_bytes(b"feature,target\n1,0\n2,1\n")
	identical_copy = tmp_path / "copy.csv"
	identical_copy.write_bytes(source.read_bytes())

	assert _dataset_content_hash(str(source)) == _dataset_content_hash(
		str(identical_copy)
	)
	assert _dataset_content_hash(str(source)) == dataset_content_hash(source)

	identical_copy.write_bytes(b"feature,target\n1,0\n2,0\n")
	assert _dataset_content_hash(str(source)) != _dataset_content_hash(
		str(identical_copy)
	)


def _manifest_for_candidate_early_stopping(
	estimator: object,
	fit_configuration: dict,
) -> dict:
	early_stopping = {
		"enabled": bool(fit_configuration.get("enabled")),
		"estimator_parameters": estimator_early_stopping_parameters(estimator),
		"fit_parameters": fit_configuration,
	}
	result = {
		"task_type": "classification",
		"optuna_enabled": True,
		"pareto_selected_trial": 0,
		"optuna_trials": [
			{
				"trial_number": 0,
				"stage_history": [
					{
						"fidelity": "high",
						"estimator_early_stopping": early_stopping,
					}
				],
			}
		],
		"final_model_source": "optuna",
	}
	return _run_manifest(
		dataset_name="early_stopping_dataset",
		dataset_source=None,
		target_column="target",
		training_data=_training_data("classification"),
		model=None,
		result=result,
		experiment_id="EXP-EARLY-STOPPING",
		mlflow_run_id="local-run",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
	)


def test_manifest_records_effective_sgd_early_stopping_configuration() -> None:
	data = _training_data("classification")
	estimator = _create_estimator("sgd", "classification", {}, 42, True)
	fit_configuration = candidate_early_stopping_fit_configuration(
		"sgd",
		estimator,
	)
	_fit_candidate(
		estimator,
		"sgd",
		data[["feature"]],
		data["target"],
		data[["feature"]],
		data["target"],
	)

	manifest = _manifest_for_candidate_early_stopping(
		estimator,
		fit_configuration,
	)
	recorded = manifest["optimizer"]["estimator_early_stopping"][
		"selected_candidate_high_fidelity"
	]
	assert recorded["enabled"] is True
	assert recorded["estimator_parameters"] == {
		"early_stopping": True,
		"n_iter_no_change": 5,
		"validation_fraction": 0.1,
	}
	assert recorded["fit_parameters"] == {
		"enabled": True,
		"method": "estimator_internal_validation",
		"n_iter_no_change": estimator.get_params()["n_iter_no_change"],
		"validation_fraction": estimator.get_params()["validation_fraction"],
	}
	assert manifest["optimizer"]["estimator_early_stopping"]["final_estimator"][
		"enabled"
	] is False


def test_manifest_represents_no_early_stopping_deterministically() -> None:
	data = _training_data("classification")
	estimator = _create_estimator(
		"random_forest",
		"classification",
		{"n_estimators": 3},
		42,
		True,
	)
	fit_configuration = candidate_early_stopping_fit_configuration(
		"random_forest",
		estimator,
	)
	_fit_candidate(
		estimator,
		"random_forest",
		data[["feature"]],
		data["target"],
		data[["feature"]],
		data["target"],
	)

	manifest = _manifest_for_candidate_early_stopping(
		estimator,
		fit_configuration,
	)
	recorded = manifest["optimizer"]["estimator_early_stopping"][
		"selected_candidate_high_fidelity"
	]
	assert recorded == {
		"enabled": False,
		"estimator_parameters": {},
		"fit_parameters": {"enabled": False},
	}


@pytest.mark.parametrize(
	("family", "method", "parameter_name"),
	[
		("lightgbm", "lightgbm_callback", None),
		("xgboost", "estimator_parameter", "early_stopping_rounds"),
		("catboost", "catboost_fit_parameter", "early_stopping_rounds"),
	],
)
def test_manifest_records_tree_estimator_early_stopping_settings(
	family: str,
	method: str,
	parameter_name: str | None,
) -> None:
	estimator = _create_estimator(family, "classification", {}, 42, True)
	fit_configuration = candidate_early_stopping_fit_configuration(
		family,
		estimator,
	)
	manifest = _manifest_for_candidate_early_stopping(
		estimator,
		fit_configuration,
	)
	recorded = manifest["optimizer"]["estimator_early_stopping"][
		"selected_candidate_high_fidelity"
	]
	assert recorded["enabled"] is True
	assert recorded["fit_parameters"]["method"] == method
	assert recorded["fit_parameters"]["stopping_rounds"] == 20
	if parameter_name is not None:
		assert recorded["estimator_parameters"][parameter_name] == 20


@pytest.mark.parametrize(
	("energy_wh", "energy_status", "measurement_type"),
	[
		(0.0, "measured", "measured"),
		(1.25, "estimated", "estimated"),
		(None, "unavailable", "unavailable"),
	],
)
def test_mlflow_logs_run_level_energy_without_collapsing_provenance(
	energy_wh: float | None,
	energy_status: str,
	measurement_type: str,
) -> None:
	result = {
		"task_type": "classification",
		"best_model_name": "fake_model",
		"final_model_name": "fake_model",
		"score": 0.75,
		"metric_used": "accuracy",
		"search_time": 1.0,
		"training_time": 1.5,
		"training_compute_time": 1.5,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
		"resource_telemetry": trainer_module.RunTelemetry(
			energy_wh=energy_wh,
			energy_status=energy_status,
			energy_source=(
				"none" if energy_status == "unavailable" else "test_energy_source"
			),
			energy_scope=(
				"unavailable" if energy_status == "unavailable" else "test scope"
			),
			energy_method=(
				"unavailable" if energy_status == "unavailable" else "test method"
			),
		),
	}

	tracking = log_mlflow_run(
		dataset_name="energy_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-ENERGY",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
	)

	assert tracking is not None
	assert has_reproducibility_manifest(tracking)
	run = mlflow.get_run(tracking["run_id"])
	assert run.data.params["resource_telemetry_energy_status"] == energy_status
	assert run.data.params["resource_telemetry_energy_source"] == (
		"none" if energy_status == "unavailable" else "test_energy_source"
	)
	assert run.data.params["resource_telemetry_energy_scope"] == (
		"unavailable" if energy_status == "unavailable" else "test scope"
	)
	assert run.data.params["resource_telemetry_energy_method"] == (
		"unavailable" if energy_status == "unavailable" else "test method"
	)
	assert run.data.params["resource_telemetry_energy_measurement_type"] == (
		measurement_type
	)
	if energy_wh is None:
		assert "resource_telemetry_energy_wh" not in run.data.metrics
	else:
		assert run.data.metrics["resource_telemetry_energy_wh"] == energy_wh
	manifest_path = mlflow.MlflowClient().download_artifacts(
		tracking["run_id"],
		"research/run_manifest.json",
	)
	manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
	assert manifest["energy"]["run_level"]["energy_wh"] == energy_wh
	assert manifest["energy"]["run_level"]["energy_status"] == energy_status
	assert (
		manifest["energy"]["run_level"]["energy_measurement_type"]
		== measurement_type
	)


def test_missing_manifest_is_not_accepted_as_reproducible() -> None:
	assert not has_reproducibility_manifest(None)
	assert not has_reproducibility_manifest({"run_id": "run-without-manifest"})


def test_carbon_scopes_and_candidate_stage_are_logged_to_mlflow(
	tmp_path: Path,
) -> None:
	run_carbon = {
		"carbon_scope": "run_level",
		"carbon_gco2e": 0.2,
		"carbon_status": "calculated",
		"carbon_unit": "gCO2e",
		"carbon_intensity_value": 400.0,
		"carbon_intensity_unit": "gCO2e/kWh",
		"carbon_intensity_source": "test factor",
		"energy_value": 0.5,
		"energy_unit": "Wh",
		"energy_status": "estimated",
		"energy_source": "calibrated_process_cpu",
		"energy_scope": "calibrated process scope",
		"energy_method": "calibrated estimate",
		"calculation_method": "energy_kWh * carbon_intensity_gCO2e_per_kWh",
		"unavailable_reason": None,
	}
	stage_carbon = {
		**run_carbon,
		"carbon_scope": "candidate_fidelity_stage",
		"carbon_gco2e": 0.1,
		"energy_value": 0.25,
		"energy_status": "measured",
		"energy_source": "windows_emi_v2",
		"energy_scope": "candidate stage",
	}
	result = {
		"task_type": "classification",
		"requested_task_type": "auto",
		"resolved_task_type": "classification",
		"best_model_name": "lgbm",
		"final_model_name": "lgbm",
		"final_model_source": "optuna",
		"score": 0.9,
		"test_score": 0.9,
		"validation_score": 0.85,
		"metric_used": "accuracy",
		"search_time": 1.0,
		"training_time": 1.5,
		"training_compute_time": 1.5,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
		"resource_telemetry": trainer_module.RunTelemetry(
			energy_wh=0.5,
			energy_status="estimated",
			energy_source="calibrated_process_cpu",
			energy_scope="calibrated process scope",
			energy_method="calibrated estimate",
			carbon_gco2e=0.2,
			carbon_status="calculated",
			carbon_intensity_value=400.0,
			carbon_intensity_unit="gCO2e/kWh",
			carbon_intensity_source="test factor",
		),
		"carbon": {
			"run_level": run_carbon,
			"flaml_aggregate_search": {
				**run_carbon,
				"carbon_scope": "flaml_aggregate_search",
				"carbon_gco2e": 0.15,
			},
			"selected_candidate": stage_carbon,
		},
		"flaml_energy": {"energy_wh": 0.375},
		"pareto_selected_energy_wh": 0.25,
		"pareto_selected_energy_status": "measured",
		"pareto_selected_energy_source": "windows_emi_v2",
		"pareto_selected_energy_scope": "candidate stage",
		"pareto_selected_energy_method": "candidate stage measurement",
		"pareto_selected_carbon": stage_carbon,
		"optuna_enabled": True,
		"optuna_status": "completed",
		"optuna_n_trials": 1,
		"optuna_completed_trials": 1,
		"optuna_pruned_trials": 0,
		"optuna_failed_trials": 0,
		"optuna_best_score": 0.85,
		"optuna_best_params": {},
		"optuna_trials": [
			{
				"trial_number": 1,
				"stage_history": [{"carbon": stage_carbon}],
			}
		],
	}

	tracking = log_mlflow_run(
		dataset_name="carbon_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-CARBON",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
	)

	assert tracking is not None
	run = mlflow.get_run(tracking["run_id"])
	assert run.data.params["requested_task_type"] == "auto"
	assert run.data.params["resolved_task_type"] == "classification"
	assert run.data.params["carbon_run_level_carbon_status"] == "calculated"
	assert run.data.metrics["carbon_run_level_gco2e"] == pytest.approx(0.2)
	assert run.data.metrics["carbon_selected_candidate_gco2e"] == pytest.approx(0.1)
	manifest_path = mlflow.MlflowClient().download_artifacts(
		tracking["run_id"],
		"research/run_manifest.json",
	)
	manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
	assert manifest["carbon"]["run_level"]["energy_status"] == "estimated"
	assert manifest["carbon"]["selected_candidate"]["carbon_gco2e"] == 0.1
	trial_path = mlflow.MlflowClient().download_artifacts(
		tracking["run_id"],
		"optuna/multifidelity_trial_history.json",
	)
	trials = json.loads(Path(trial_path).read_text(encoding="utf-8"))
	assert trials[0]["stage_history"][0]["carbon"]["carbon_status"] == "calculated"
	assert not has_reproducibility_manifest(
		{
			"run_id": "run-with-failed-manifest",
			"research_manifest_status": "failed",
			"research_manifest_artifact_path": "research/run_manifest.json",
		}
	)


def test_long_carbon_parameter_reproduces_windows_filestore_failure(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	if os.name != "nt":
		pytest.skip("Windows FileStore path limit is platform-specific")

	tracking_root_length = 147
	padding_length = tracking_root_length - len(str(tmp_path)) - 1
	if padding_length < 1:
		pytest.skip("Temporary path is too long to reproduce the original layout")
	tracking_root = tmp_path / ("r" * padding_length)
	long_parameter = (
		"carbon_flaml_aggregate_search_"
		"carbon_intensity_gco2e_per_kwh"
	)
	monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tracking_root))
	monkeypatch.setenv(
		"MLFLOW_EXPERIMENT_NAME",
		"BudgetAwareAutoML long-path reproduction",
	)

	previous_tracking_uri = mlflow.get_tracking_uri()
	try:
		mlflow.set_tracking_uri(tracking_root.resolve().as_uri())
		experiment = mlflow.set_experiment(
			"BudgetAwareAutoML long-path reproduction"
		)
		run_id = ""
		try:
			with mlflow.start_run() as run:
				run_id = str(run.info.run_id)
				params_dir = (
					tracking_root
					/ str(experiment.experiment_id)
					/ run_id
					/ "params"
				)
				failing_path = params_dir / long_parameter
				assert len(str(failing_path)) >= 260
				mlflow.log_params(
					{
						"carbon_flaml_aggregate_search_carbon_status": "calculated",
						"carbon_flaml_aggregate_search_carbon_unit": "gCO2e",
						"carbon_flaml_aggregate_search_carbon_intensity_value": "400",
						"carbon_flaml_aggregate_search_carbon_intensity_unit": (
							"gCO2e/kWh"
						),
					}
				)
				assert (
					params_dir
					/ "carbon_flaml_aggregate_search_carbon_intensity_unit"
				).is_file()
				mlflow.log_param(long_parameter, "400")
		except FileNotFoundError:
			pass
		else:
			pytest.skip("This Windows environment supports the long MLflow path")

		assert mlflow.get_run(run_id).info.status == "FAILED"
		assert not (params_dir / long_parameter).exists()
	finally:
		mlflow.set_tracking_uri(previous_tracking_uri)


def test_long_multifidelity_metric_uses_windows_safe_alias_in_file_store(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	if os.name != "nt":
		pytest.skip("Windows FileStore path limit is platform-specific")

	tracking_root_length = 157
	padding_length = tracking_root_length - len(str(tmp_path)) - 1
	if padding_length < 1:
		pytest.skip("Temporary path is too long to reproduce the original layout")
	tracking_root = tmp_path / ("r" * padding_length)
	monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tracking_root))
	monkeypatch.setenv(
		"MLFLOW_EXPERIMENT_NAME",
		"BudgetAwareAutoML long-metric path test",
	)
	long_metric = "multifidelity_potential_full_fidelity_resource"
	previous_tracking_uri = mlflow.get_tracking_uri()
	try:
		tracking = log_mlflow_run(
			dataset_name="long_metric_dataset",
			target_column="target",
			result={
				"task_type": "classification",
				"best_model_name": "fake_model",
				"score": 0.75,
				"metric_used": "accuracy",
				"search_time": 1.0,
				"training_time": 1.0,
				"cpu_usage": 20.0,
				"ram_usage": 50.0,
				"carbon": {
					"flaml_aggregate_search": {
						"carbon_intensity_unit": "gCO2e/kWh",
						"carbon_intensity_value": 400.0,
					}
				},
				"optuna_enabled": True,
				"optuna_status": "completed",
				"optuna_trials": [
					{
						"status": "completed",
						"stage_history": [
							{
								"potential_full_fidelity_resource": 100.0,
								"actual_resource_consumed": 50.0,
							}
						],
					}
				],
			},
			experiment_id="long-metric-path",
			timestamp="2026-11-25T10:00:00+00:00",
			random_seed=42,
			time_budget=30,
		)
		assert tracking is not None
		run_id = str(tracking["run_id"])
		run = mlflow.get_run(run_id)
		assert run.info.status == "FINISHED"

		metrics_directory = (
			tracking_root.resolve()
			/ str(tracking["experiment_id"])
			/ run_id
			/ "metrics"
		)
		assert len(str(metrics_directory / long_metric)) >= 260
		assert tracking["research_manifest_status"] == "logged"

		map_path = mlflow.MlflowClient().download_artifacts(
			run_id,
			"research/metric_key_map.json",
		)
		metric_key_map = json.loads(
			Path(map_path).read_text(encoding="utf-8")
		)
		metric_alias = next(
			alias
			for alias, original in metric_key_map.items()
			if original == long_metric
		)
		assert len(str(metrics_directory / metric_alias)) < 260
		assert run.data.metrics[metric_alias] == pytest.approx(100.0)
		assert run.data.metrics["accuracy"] == pytest.approx(0.75)
		assert "accuracy" not in metric_key_map.values()
		assert run.data.tags["project"] == "BudgetAwareAutoML"

		parameter_map_path = mlflow.MlflowClient().download_artifacts(
			run_id,
			"research/parameter_key_map.json",
		)
		parameter_key_map = json.loads(
			Path(parameter_map_path).read_text(encoding="utf-8")
		)
		assert (
			"carbon_flaml_aggregate_search_carbon_intensity_unit"
			in parameter_key_map.values()
		)
	finally:
		mlflow.set_tracking_uri(previous_tracking_uri)


def test_windows_safe_metric_aliases_are_deterministic_and_collision_checked(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	if os.name != "nt":
		pytest.skip("Windows FileStore path limit is platform-specific")

	metrics_directory = tmp_path / ("d" * 80)
	long_metric = "m" * 100
	values = {"accuracy": 0.75, long_metric: 1.0}
	metrics, metric_key_map = (
		mlflow_tracker_module._windows_safe_mlflow_metrics(
			values,
			metrics_directory,
		)
	)
	metrics_again, metric_key_map_again = (
		mlflow_tracker_module._windows_safe_mlflow_metrics(
			values,
			metrics_directory,
		)
	)
	assert metrics == metrics_again
	assert metric_key_map == metric_key_map_again
	assert metrics["accuracy"] == pytest.approx(0.75)
	assert "accuracy" not in metric_key_map.values()
	metric_alias = next(
		alias
		for alias, original in metric_key_map.items()
		if original == long_metric
	)
	assert len(str(metrics_directory.resolve() / metric_alias)) < 260

	parameters, parameter_key_map = (
		mlflow_tracker_module._windows_safe_mlflow_parameters(
			values,
			metrics_directory,
		)
	)
	assert parameters == metrics
	assert parameter_key_map == metric_key_map

	class _FixedDigest:
		def hexdigest(self) -> str:
			return "0" * 64

	monkeypatch.setattr(
		mlflow_tracker_module.hashlib,
		"sha256",
		lambda _: _FixedDigest(),
	)
	with pytest.raises(RuntimeError, match="MLflow metric key alias collision"):
		mlflow_tracker_module._windows_safe_mlflow_metrics(
			{
				"x" * 100 + "a": 1.0,
				"x" * 100 + "b": 2.0,
			},
			metrics_directory,
		)


def test_manifest_logging_failure_marks_mlflow_run_failed(
	monkeypatch: pytest.MonkeyPatch,
	caplog: pytest.LogCaptureFixture,
) -> None:
	original_log_dict = mlflow.log_dict

	def fail_manifest_logging(value, artifact_file, **kwargs):
		if artifact_file == "research/run_manifest.json":
			raise RuntimeError("manifest artifact unavailable")
		return original_log_dict(value, artifact_file, **kwargs)

	monkeypatch.setattr(mlflow, "log_dict", fail_manifest_logging)
	tracking = log_mlflow_run(
		dataset_name="manifest_failure_dataset",
		target_column="target",
		result={
			"task_type": "classification",
			"best_model_name": "fake_model",
			"score": 0.5,
			"metric_used": "accuracy",
			"search_time": 1.0,
			"training_time": 1.0,
			"cpu_usage": 1.0,
			"ram_usage": 1.0,
		},
		experiment_id="EXP-MANIFEST-FAILURE",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
	)

	assert tracking is None
	experiment = mlflow.get_experiment_by_name("BudgetAwareAutoML tests")
	assert experiment is not None
	runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
	assert len(runs) == 1
	run = mlflow.get_run(str(runs.iloc[0]["run_id"]))
	assert run.info.status == "FAILED"
	assert run.data.metrics["accuracy"] == 0.5
	assert not has_reproducibility_manifest(tracking)
	assert "MLflow tracking failed" in caplog.text


def test_run_manifest_captures_reproducibility_fields_without_sensitive_paths(
	tmp_path: Path,
) -> None:
	data = _training_data("classification")
	result = {
		"task_type": "classification",
		"best_model_name": "lgbm",
		"final_model_name": "lgbm",
		"flaml_selected_model_family": "random_forest",
		"final_model_family": "lightgbm",
		"final_model_source": "optuna",
		"final_model_params": {"n_estimators": 100},
		"final_selection_method": "pareto",
		"score": 0.8,
		"metric_used": "accuracy",
		"search_time": 7.0,
		"training_time": 9.0,
		"training_compute_time": 9.0,
		"held_out_evaluation_time": 0.5,
		"end_to_end_elapsed_time": 10.0,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
		"optuna_enabled": True,
		"training_mode": "contribution",
		"training_budget_definition": (
			"Search and final refit; held-out evaluation is excluded."
		),
		"data_split_id": "sha256:fixed-split",
		"train_samples": 16,
		"validation_samples": 2,
		"test_samples": 2,
		"flaml_time_budget": 7.0,
		"flaml_trial_limit": 1.75,
		"flaml_overrun_margin_seconds": 0.0,
		"final_training_reserve_seconds": 1.0,
		"optuna_minimum_candidate_reserve_seconds": 0.0,
		"post_training_reserve_seconds": 1.0,
		"optuna_min_remaining_seconds": 2.0,
		"optuna_n_trials": 4,
		"pareto_analysis": {
			"schema_version": "1.0",
			"methodology": {
				"quality_tolerance": 0.0,
				"energy_tolerance": 0.0,
			},
		},
		"pareto_selected_trial": 2,
		"pareto_selected_energy_wh": 0.2,
		"pareto_selected_energy_status": "measured",
		"pareto_selected_energy_source": "windows_emi_v2",
		"pareto_selected_energy_scope": "Intel RAPL package domain",
		"pareto_selected_energy_method": "validated package counter delta",
		"pareto_selected_energy_measurement_type": "measured",
		"pareto_selected_fidelity": "high",
		"optuna_trials": [
			{
				"stage_history": [
					{
						"energy_status": "measured",
						"energy_source": "windows_emi_v2",
						"energy_scope": "Intel RAPL package domain",
						"energy_method": "validated package counter delta",
						"energy_measurement_type": "measured",
					}
				]
			}
		],
		"resource_telemetry": trainer_module.RunTelemetry(
			energy_wh=12.0,
			energy_status="estimated",
			energy_source="calibrated_process_cpu",
			energy_scope="process-attributed CPU energy",
			energy_method="accepted calibration CPU-time model",
		),
		"flaml_energy": {
			"energy_wh": 8.0,
			"measurement_level": "aggregate_search",
			"candidate_energy_comparison_eligible": False,
		},
	}
	source = tmp_path / "iris.csv"
	source.write_text(data.to_csv(index=False), encoding="utf-8")
	source_path = str(source)

	tracking = log_mlflow_run(
		dataset_name="classification_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-MANIFEST",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
		training_data=data,
		dataset_source=source_path,
	)

	assert tracking is not None
	manifest_path = mlflow.MlflowClient().download_artifacts(
		tracking["run_id"],
		"research/run_manifest.json",
	)
	manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
	assert manifest["identity"]["experiment_id"] == "EXP-MANIFEST"
	assert manifest["identity"]["mlflow_run_id"] == tracking["run_id"]
	assert manifest["identity"]["replicate_run_identity"] == "EXP-MANIFEST"
	assert manifest["data"]["dataset_filename"] == "iris.csv"
	assert manifest["data"]["dataset_content_hash"] == dataset_content_hash(
		source
	)
	assert manifest["data"]["dataset_content_hash"] == runner_dataset_content_hash(
		source
	)
	assert manifest["data"]["row_count"] == 20
	assert manifest["data"]["feature_count"] == 1
	assert manifest["split"]["random_seed"] == 42
	assert manifest["split"]["data_split_id"] == "sha256:fixed-split"
	assert manifest["split"]["strategy"].startswith("80/10/10")
	assert manifest["budget"]["requested_training_budget_seconds"] == 10
	assert manifest["budget"]["end_to_end_elapsed_time_seconds"] is None
	assert "sampled immediately before research/run_manifest.json is written" in (
		manifest["budget"]["end_to_end_elapsed_time_boundary"].lower()
	)
	assert "runner durable-output writing" in (
		manifest["budget"]["end_to_end_elapsed_time_boundary"]
	)
	assert manifest["budget"]["mode"] == "contribution"
	assert manifest["budget"]["flaml_allocation_seconds"] == 7.0
	assert manifest["budget"]["flaml_overrun_margin_seconds"] == 0.0
	assert manifest["budget"]["candidate_search_reserve_seconds"] == 0.0
	assert manifest["budget"]["post_training_reserve_seconds"] == 1.0
	assert manifest["optimizer"]["optuna_enabled"] is True
	assert manifest["optimizer"]["flaml"] == {
		"metric": "accuracy",
		"random_seed": 42,
		"n_jobs": 1,
		"train_time_limit_seconds": 1.75,
	}
	assert manifest["optimizer"]["optuna"]["n_trials"] == 4
	assert manifest["optimizer"]["optuna"]["min_remaining_seconds"] == 2.0
	assert manifest["optimizer"]["fidelity_ladder"] == {
		"low": 0.25,
		"medium": 0.5,
		"high": 1.0,
	}
	assert manifest["optimizer"]["promotion"]["policy"] == "median_with_tolerance"
	assert manifest["optimizer"]["promotion"]["minimum_history"] == 1
	assert manifest["selection"]["selected_model"] == "lgbm"
	assert (
		manifest["selection"]["flaml_selected_model_family"]
		== "random_forest"
	)
	assert manifest["selection"]["selected_model_family"] == "lightgbm"
	assert manifest["selection"]["final_selection_method"] == "pareto"
	assert manifest["selection"]["pareto_tolerances"] == {
		"quality": 0.0,
		"energy": 0.0,
	}
	assert manifest["selection"]["pareto_methodology_version"] == "1.0"
	assert manifest["selection"]["selected_optuna_trial"] == 2
	assert manifest["energy"]["run_level"]["energy_measurement_type"] == "estimated"
	assert manifest["energy"]["candidate_level"]["selected_candidate"]["energy_wh"] == 0.2
	assert (
		manifest["energy"]["run_level"]["energy_wh"]
		!= manifest["energy"]["candidate_level"]["selected_candidate"]["energy_wh"]
	)
	assert manifest["energy"]["candidate_level"]["stage_provenance"][0][
		"energy_measurement_type"
	] == "measured"
	assert manifest["environment"]["python_version"]
	assert manifest["environment"]["operating_system"]["system"]
	assert "cpu_model" in manifest["environment"]
	assert manifest["environment"]["package_versions"]["optuna"]
	assert _dataset_filename(r"C:\Users\Researcher\private\iris.csv") == "iris.csv"

	def manifest_keys(value):
		if isinstance(value, dict):
			for key, item in value.items():
				yield key
				yield from manifest_keys(item)
		elif isinstance(value, list):
			for item in value:
				yield from manifest_keys(item)

	assert not {
		"machine_name",
		"hostname",
		"username",
		"user",
		"home_directory",
		"password",
		"token",
		"secret",
	}.intersection(manifest_keys(manifest))
	serialized = json.dumps(manifest, allow_nan=False)
	assert "C:\\Users\\Researcher" not in serialized
	assert "private\\iris.csv" not in serialized


def test_end_to_end_time_uses_one_pre_manifest_boundary(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	report = tmp_path / "report.md"
	report.write_text("completed workflow report", encoding="utf-8")
	clock = SimpleNamespace(now=120.0)
	events: list[str] = []
	original_log_dict = mlflow.log_dict
	original_log_metric = mlflow.log_metric
	original_log_artifact = mlflow.log_artifact

	def sample_clock() -> float:
		events.append("sample")
		return clock.now

	def log_report(path: str, artifact_path: str | None = None) -> None:
		events.append("report")
		clock.now += 5.0
		original_log_artifact(path, artifact_path=artifact_path)

	def log_dict(value: object, artifact_file: str) -> None:
		if artifact_file == "model/final_model_metadata.json":
			events.append("model")
			clock.now += 3.0
		elif artifact_file == "research/run_manifest.json":
			events.append("manifest")
			clock.now += 7.0
		original_log_dict(value, artifact_file)

	def log_metric(key: str, value: float, *args, **kwargs) -> None:
		if key == "end_to_end_elapsed_time":
			events.append("metric")
		original_log_metric(key, value, *args, **kwargs)

	monkeypatch.setattr(
		mlflow_tracker_module,
		"time",
		SimpleNamespace(monotonic=sample_clock),
	)
	monkeypatch.setattr(mlflow, "log_artifact", log_report)
	monkeypatch.setattr(mlflow, "log_dict", log_dict)
	monkeypatch.setattr(mlflow, "log_metric", log_metric)
	result = {
		"task_type": "classification",
		"best_model_name": "fake_model",
		"final_model_name": "fake_model",
		"final_model_params": {},
		"score": 0.8,
		"metric_used": "accuracy",
		"search_time": 7.0,
		"training_time": 9.0,
		"training_compute_time": 9.0,
		"held_out_evaluation_time": 4.0,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
	}

	tracking = log_mlflow_run(
		dataset_name="timed_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-TIMED",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
		end_to_end_started_at=90.0,
		artifacts=(report,),
	)

	assert tracking is not None
	assert tracking["end_to_end_elapsed_time"] == pytest.approx(38.0)
	assert events == ["report", "model", "sample", "manifest", "metric"]
	assert events.index("report") < events.index("model")
	assert events.index("model") < events.index("sample")
	assert events.index("sample") < events.index("manifest")
	assert events.index("manifest") < events.index("metric")
	run = mlflow.get_run(tracking["run_id"])
	assert run.data.metrics["end_to_end_elapsed_time"] == pytest.approx(38.0)
	manifest_path = mlflow.MlflowClient().download_artifacts(
		tracking["run_id"],
		"research/run_manifest.json",
	)
	manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
	assert manifest["budget"]["end_to_end_elapsed_time_seconds"] == pytest.approx(
		38.0
	)
	assert manifest["budget"]["training_compute_time_seconds"] == 9.0
	assert manifest["budget"]["held_out_evaluation_time_seconds"] == 4.0
	assert clock.now == pytest.approx(135.0)


def test_model_artifact_is_skipped_when_deadline_reserve_is_too_small(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(
		mlflow_tracker_module,
		"time",
		SimpleNamespace(monotonic=lambda: 120.0),
	)
	training_data = _training_data("classification")
	model = DummyClassifier().fit(
		training_data[["feature"]],
		training_data["target"],
	)
	result = {
		"task_type": "classification",
		"best_model_name": "dummy",
		"final_model_name": "dummy",
		"final_model_family": "dummy",
		"final_model_source": "flaml",
		"final_model_params": {},
		"final_selection_method": "flaml_budget_constrained",
		"score": 0.5,
		"validation_score": 0.5,
		"test_score": 0.5,
		"metric_used": "accuracy",
		"search_time": 1.0,
		"training_time": 1.0,
		"training_compute_time": 1.0,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
	}

	tracking = log_mlflow_run(
		dataset_name="deadline_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-DEADLINE-ARTIFACT",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=30,
		model=model,
		deadline=140.0,
	)

	assert tracking is not None
	assert tracking["model_artifact_status"] == "skipped_budget_reserve"
	manifest_path = mlflow.MlflowClient().download_artifacts(
		tracking["run_id"],
		"research/run_manifest.json",
	)
	assert Path(manifest_path).is_file()


@pytest.mark.parametrize("energy_wh", [float("nan"), float("inf"), -0.1])
def test_invalid_run_level_energy_fails_closed(energy_wh: float) -> None:
	result = {
		"task_type": "classification",
		"best_model_name": "fake_model",
		"score": 0.5,
		"metric_used": "accuracy",
		"search_time": 1.0,
		"training_time": 1.0,
		"cpu_usage": 1.0,
		"ram_usage": 1.0,
		"resource_telemetry": trainer_module.RunTelemetry(
			energy_wh=energy_wh,
			energy_status="measured",
			energy_source="invalid_source",
			energy_scope="invalid scope",
			energy_method="invalid method",
		),
	}

	tracking = log_mlflow_run(
		dataset_name="invalid_energy",
		target_column="target",
		result=result,
		experiment_id="EXP-INVALID-ENERGY",
		timestamp="2026-10-29T10:00:00+05:30",
		random_seed=42,
		time_budget=10,
	)

	assert tracking is None


@pytest.mark.parametrize(
	("task_type", "task_metric", "other_metric"),
	[("classification", "accuracy", "r2"), ("regression", "r2", "accuracy")],
)
def test_training_logs_task_specific_mlflow_run(
	task_type: str,
	task_metric: str,
	other_metric: str,
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
) -> None:
	time_budget = 30
	result, run_id = _run_for_task(
		task_type,
		monkeypatch,
		tmp_path,
		time_budget=time_budget,
	)
	run = mlflow.get_run(run_id)

	assert run.info.status == "FINISHED"
	expected_params = {
		"dataset_name": f"{task_type}_dataset",
		"target_column": "target",
		"task_type": task_type,
		"requested_task_type": "auto",
		"resolved_task_type": task_type,
		"best_model": "fake_model",
		"flaml_selected_model": "fake_model",
		"final_model_name": "fake_model",
		"flaml_selected_model_family": "random_forest",
		"final_model_family": "random_forest",
		"final_model_source": "flaml",
		"final_selection_method": "flaml",
		"time_budget": str(time_budget),
		"random_seed": "42",
		"metric_used": task_metric,
		"preprocessing_fit_scope": "train_only",
		"budget_status": "within_budget",
		"budget_exceeded": "False",
		"budget_exceeded_reason": "",
		"optuna_budget_status": "disabled",
		"optuna_budget_exceeded": "False",
		"optuna_budget_exceeded_reason": "",
		"optuna_enabled": "False",
		"optuna_status": "disabled_by_configuration",
		"optuna_model_family": "random_forest",
		"optuna_model_name": "fake_model",
		"optuna_n_trials": "0",
		"optuna_trial_limit": "0",
		"optuna_requested_trial_limit": "0",
		"optuna_stop_reason": "disabled_by_configuration",
		"optuna_completed_trials": "0",
		"optuna_pruned_trials": "0",
		"optuna_failed_trials": "0",
		"multi_fidelity_enabled": "False",
		"fidelity_strategy": "successive_halving_median",
		"fidelity_levels": '{"high": 1.0, "low": 0.25, "medium": 0.5}',
		"fidelity_resource_parameters": '{"catboost": "iterations", "extra_trees": "n_estimators", "lightgbm": "n_estimators", "logistic_l1": "max_iter", "random_forest": "n_estimators", "sgd": "max_iter", "xgboost": "n_estimators", "xgboost_limitdepth": "n_estimators"}',
		"promotion_rule": (
			"Promote when validation score is at least the same-fidelity median "
			"minus the configured tolerance; promote first candidates and continue "
			"promoting until the minimum comparison history is available; ties promote."
		),
		"promotion_policy": "median_with_tolerance",
		"promotion_tolerance": "1e-08",
		"minimum_comparison_count": "1",
	}
	telemetry = result["resource_telemetry"]
	expected_params.update(
		{
			"resource_telemetry_energy_wh": (
				str(telemetry.energy_wh)
				if telemetry.energy_wh is not None
				else ""
			),
			"resource_telemetry_energy_status": telemetry.energy_status,
			"resource_telemetry_energy_source": telemetry.energy_source,
			"resource_telemetry_energy_scope": telemetry.energy_scope,
			"resource_telemetry_energy_method": telemetry.energy_method,
			"resource_telemetry_energy_measurement_type": (
				"estimated"
				if telemetry.energy_status == "estimated"
				else "measured"
				if telemetry.energy_status in {"measured", "calculated"}
				else "unavailable"
			),
		}
	)
	for scope, carbon_record in result["carbon"].items():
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
				expected_params[f"{prefix}_{field}"] = str(value)
	for field in (
		"energy_status",
		"energy_source",
		"energy_scope",
		"energy_method",
		"measurement_level",
	):
		value = result["final_refit_energy"].get(field)
		if value is not None:
			expected_params[f"final_refit_{field}"] = str(value)
	assert run.data.params == expected_params
	expected_metrics = {
		task_metric,
		"validation_score",
		"final_refit_validation_score",
		"test_score",
		"search_time",
		"training_time",
		"training_compute_time",
		"held_out_evaluation_time",
		"end_to_end_elapsed_time",
		"cpu_usage",
		"ram_usage",
		"flaml_selection_score",
		"final_training_time",
		"optuna_time",
		"optuna_trial_count",
		"optuna_n_trials",
		"optuna_completed_trials",
		"optuna_pruned_trials",
		"optuna_failed_trials",
		"multifidelity_trial_count",
		"multifidelity_completed_trials",
		"multifidelity_budget_limited_trials",
		"multifidelity_low_evaluations",
		"multifidelity_medium_evaluations",
		"multifidelity_high_evaluations",
		"multifidelity_total_candidates",
		"multifidelity_completed_candidates",
		"multifidelity_stopped_candidates",
		"multifidelity_promoted_candidates",
		"multifidelity_low_fidelity_stops",
		"multifidelity_medium_fidelity_stops",
		"multifidelity_high_fidelity_completions",
		"multifidelity_candidate_stop_rate",
	}
	if telemetry.energy_wh is not None:
		expected_metrics.add("resource_telemetry_energy_wh")
	if result["final_refit_energy"].get("energy_wh") is not None:
		expected_metrics.add("final_refit_energy_wh")
	for scope, carbon_record in result["carbon"].items():
		carbon_value = carbon_record.get("carbon_gco2e")
		if carbon_value is not None:
			metric_name = f"carbon_{scope}_gco2e"
			expected_metrics.add(metric_name)
			assert run.data.metrics[metric_name] == pytest.approx(carbon_value)
	assert set(run.data.metrics) == expected_metrics
	assert other_metric not in run.data.metrics
	assert run.data.metrics[task_metric] == pytest.approx(result["score"])
	assert run.data.metrics["training_compute_time"] <= result["training_compute_time"]
	assert (
		run.data.metrics["end_to_end_elapsed_time"]
		<= result["end_to_end_elapsed_time"]
	)
	assert run.data.tags["project"] == "BudgetAwareAutoML"
	assert run.data.tags["task_type"] == task_type
	assert run.data.tags["dataset_name"] == f"{task_type}_dataset"
	assert run.data.tags["target_column"] == "target"
	assert run.data.tags["best_model"] == "fake_model"
	assert run.data.tags["experiment_id"] == "EXP-0001"
	assert len(run.inputs.dataset_inputs) == 1
	dataset_input = run.inputs.dataset_inputs[0]
	assert dataset_input.dataset.name == f"{task_type}_dataset"
	assert json.loads(dataset_input.dataset.source)["uri"] == str(
		tmp_path / f"{task_type}_dataset.csv"
	)
	assert "target" in dataset_input.dataset.schema
	assert any(artifact.path == "reports" for artifact in mlflow.MlflowClient().list_artifacts(run_id))
	manifest_path = mlflow.MlflowClient().download_artifacts(
		run_id,
		"research/run_manifest.json",
	)
	manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
	assert manifest["identity"]["experiment_id"] == "EXP-0001"
	assert manifest["identity"]["mlflow_run_id"] == run_id
	assert manifest["data"]["dataset_content_hash"] == dataset_content_hash(
		tmp_path / f"{task_type}_dataset.csv"
	)
	assert "parsed_dataframe_content_hash" not in manifest["data"]
	assert manifest["split"]["data_split_id"] == result["data_split_id"]
	assert manifest["budget"]["mode"] == "baseline"
	assert (
		manifest["budget"]["end_to_end_elapsed_time_seconds"]
		<= result["end_to_end_elapsed_time"]
	)
	assert (
		run.data.metrics["end_to_end_elapsed_time"]
		<= result["end_to_end_elapsed_time"]
	)
	assert not any(
		artifact.path == "optuna"
		for artifact in mlflow.MlflowClient().list_artifacts(run_id)
	)


def test_mlflow_failure_does_not_break_training_or_csv_history(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	caplog: pytest.LogCaptureFixture,
) -> None:
	monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoML)
	monkeypatch.setattr(AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path / "reports")
	log_path = tmp_path / "experiment_log.csv"
	monkeypatch.setattr(trainer_module.ExperimentLogger, "DEFAULT_LOG_PATH", log_path)
	monkeypatch.setattr(
		trainer_module,
		"fit_final_model",
		lambda **_: SimpleNamespace(
			predict=lambda features: [0] * len(features)
		),
	)
	monkeypatch.setattr(
		mlflow,
		"set_experiment",
		lambda _: (_ for _ in ()).throw(RuntimeError("tracking unavailable")),
	)

	result = AutoMLTrainer(
		_training_data("classification"),
		"target",
		algorithm_mode="baseline",
	).run()

	assert result["task_type"] == "classification"
	assert result["mlflow_tracking"] is None
	assert not has_reproducibility_manifest(result["mlflow_tracking"])
	assert pd.read_csv(log_path)["experiment_id"].tolist() == ["EXP-0001"]
	assert "MLflow tracking failed" in caplog.text


@pytest.mark.skipif(os.name != "nt", reason="Windows FileStore path limit")
@pytest.mark.parametrize(
	("path_kind", "dataset_input", "optuna_enabled"),
	[
		("dataset", True, False),
		("optuna", False, True),
	],
)
def test_research_path_preflight_precedes_experiment_creation(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	path_kind: str,
	dataset_input: bool,
	optuna_enabled: bool,
) -> None:
	monkeypatch.setattr(
		ResearchExecutionContext,
		"assert_active",
		lambda self: None,
	)
	study_dir = tmp_path / ("r" * 120)
	attempt_dir = (
		study_dir / "conditions" / "condition-1" / "attempts" / ("a" * 32)
	)
	context = ResearchExecutionContext(
		study_id="short-alias-study",
		condition_id="condition-1",
		attempt_id="a" * 32,
		method="proposed",
		study_output_dir=study_dir,
		condition_output_dir=attempt_dir,
		tracking_uri=str(attempt_dir / "mf"),
		experiment_name="BudgetAwareAutoML-research-short-alias-study",
	)
	experiment_calls: list[str] = []
	monkeypatch.setattr(
		mlflow,
		"set_experiment",
		lambda name: experiment_calls.append(name),
	)
	result = {
		"task_type": "classification",
		"best_model_name": "fake_model",
		"score": 0.75,
		"metric_used": "accuracy",
		"search_time": 1.0,
		"training_time": 1.0,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
		"optuna_enabled": optuna_enabled,
	}
	if optuna_enabled:
		result["optuna_status"] = "completed"

	tracking = log_mlflow_run(
		dataset_name=f"path_guard_{path_kind}_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-PATH-GUARD",
		timestamp="2026-11-25T10:00:00Z",
		random_seed=42,
		time_budget=30,
		training_data=_training_data("classification") if dataset_input else None,
		research_context=context,
	)

	assert tracking is None
	assert experiment_calls == []


def test_application_path_validation_order_remains_unchanged(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	events: list[str] = []
	monkeypatch.setattr(
		mlflow,
		"set_experiment",
		lambda name: (
			events.append("set_experiment")
			or SimpleNamespace(experiment_id="123456789012345678")
		),
	)

	def reject_at_existing_validation(*args, **kwargs) -> None:
		events.append("path_validation")
		raise ValueError("controlled path rejection")

	monkeypatch.setattr(
		mlflow_tracker_module,
		"_validate_windows_mlflow_paths",
		reject_at_existing_validation,
	)
	tracking = log_mlflow_run(
		dataset_name="application_dataset",
		target_column="target",
		result={
			"task_type": "classification",
			"best_model_name": "fake_model",
			"score": 0.75,
			"metric_used": "accuracy",
			"search_time": 1.0,
			"training_time": 1.0,
			"cpu_usage": 10.0,
			"ram_usage": 20.0,
		},
		experiment_id="EXP-APPLICATION",
		timestamp="2026-11-25T10:00:00Z",
		random_seed=42,
		time_budget=30,
	)

	assert tracking is None
	assert events == ["set_experiment", "path_validation"]


def test_dataset_logging_failure_does_not_break_run_or_other_tracking(
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	caplog: pytest.LogCaptureFixture,
) -> None:
	monkeypatch.setattr(trainer_module, "AutoML", _FakeAutoMLWithModel)
	monkeypatch.setattr(
		mlflow_tracker_module,
		"OPTIONAL_MODEL_ARTIFACT_RESERVE_SECONDS",
		0.0,
	)
	monkeypatch.setattr(AutoMLTrainer, "REPORTS_DIRECTORY", tmp_path / "reports")
	monkeypatch.setattr(
		trainer_module.ExperimentLogger,
		"DEFAULT_LOG_PATH",
		tmp_path / "experiment_log.csv",
	)
	monkeypatch.setattr(trainer_module.psutil, "cpu_percent", lambda: 20.0)
	monkeypatch.setattr(
		trainer_module.psutil,
		"virtual_memory",
		lambda: SimpleNamespace(percent=50.0),
	)
	monkeypatch.setattr(
		mlflow,
		"log_input",
		lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("dataset tracking unavailable")),
	)

	result, run_id = _run_for_task(
		"classification",
		monkeypatch,
		tmp_path,
		automl_class=_FakeAutoMLWithModel,
	)
	run = mlflow.get_run(run_id)

	assert result["task_type"] == "classification"
	assert run.info.status == "FINISHED"
	assert run.data.metrics["accuracy"] == pytest.approx(result["score"])
	assert run.data.tags["dataset_name"] == "classification_dataset"
	artifact_paths = {
		artifact.path for artifact in mlflow.MlflowClient().list_artifacts(run_id)
	}
	assert {"model", "reports"}.issubset(artifact_paths)
	assert "MLflow could not log the dataset" in caplog.text
	assert result["mlflow_tracking"]["model_artifact_status"] == "logged"
	logged_model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
	assert len(logged_model.predict(pd.DataFrame({"feature": [100, 101]}))) == 2


def test_supported_sklearn_model_is_logged(tmp_path: Path) -> None:
	model = DummyClassifier(strategy="most_frequent").fit([[0], [1]], [0, 1])
	result = {
		"task_type": "classification",
		"best_model_name": "dummy",
		"score": 0.5,
		"metric_used": "accuracy",
		"search_time": 0.1,
		"training_time": 0.2,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
	}

	log_mlflow_run(
		dataset_name="model_dataset",
		target_column="target",
		result=result,
		experiment_id="EXP-0001",
		timestamp="2026-10-26T10:00:00+05:30",
		random_seed=42,
		time_budget=30,
		model=model,
	)

	experiment = mlflow.get_experiment_by_name("BudgetAwareAutoML tests")
	assert experiment is not None
	runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
	assert len(runs) == 1
	artifacts = mlflow.MlflowClient().list_artifacts(str(runs.iloc[0]["run_id"]))
	assert any(artifact.path == "model" for artifact in artifacts)


def test_optuna_metadata_and_trial_artifacts_are_logged() -> None:
	result = {
		"task_type": "classification",
		"best_model_name": "lgbm",
		"score": 0.9,
		"metric_used": "accuracy",
		"validation_score": 0.88,
		"final_refit_validation_score": 0.88,
		"search_time": 1.0,
		"training_time": 1.5,
		"training_compute_time": 1.5,
		"cpu_usage": 10.0,
		"ram_usage": 20.0,
		"budget_status": "fit_completed_after_deadline",
		"budget_exceeded": True,
		"budget_exceeded_reason": "The synchronous fit finished late.",
		"optuna_budget_status": "fit_completed_after_optuna_deadline",
		"optuna_budget_exceeded": True,
		"optuna_budget_exceeded_reason": (
			"An Optuna fidelity-stage operation crossed the Optuna deadline."
		),
		"optuna_enabled": True,
		"optuna_status": "completed",
		"optuna_model_family": "lightgbm",
		"optuna_model_name": "lgbm",
		"final_model_family": "lightgbm",
		"final_model_name": "lgbm",
		"flaml_selected_model_family": "lightgbm",
		"final_model_source": "optuna",
		"final_model_params": {"learning_rate": 0.03, "max_depth": 5},
		"flaml_selection_score": 0.82,
		"final_selection_method": "pareto",
		"final_selection_objectives": ["validation_accuracy", "energy_wh"],
		"pareto_candidate_count": 1,
		"pareto_frontier_size": 1,
		"pareto_excluded_candidate_count": 0,
		"pareto_selected_trial": 1,
		"pareto_selected_model_family": "lightgbm",
		"pareto_selected_validation_score": 0.85,
		"pareto_selected_energy_wh": 0.2,
		"pareto_selected_energy_status": "measured",
		"pareto_selected_energy_source": "windows_emi_v2",
		"pareto_selected_energy_scope": "Intel RAPL package domain",
		"pareto_selected_energy_method": "validated package counter delta converted to Wh",
		"pareto_selected_energy_measurement_type": "measured",
		"pareto_selected_fidelity": "high",
		"pareto_selected_resource": {"parameter": "n_estimators", "allocated": 200},
		"pareto_exclusion_counts_by_reason": {},
		"pareto_analysis": {"eligible_count": 1, "frontier_size": 1},
		"optuna_best_trial": 1,
		"optuna_n_trials": 2,
		"optuna_trial_limit": 20,
		"optuna_requested_trial_limit": 20,
		"optuna_stop_reason": "insufficient_safe_time_for_next_candidate",
		"optuna_completed_trials": 1,
		"optuna_pruned_trials": 1,
		"optuna_failed_trials": 0,
		"optuna_best_score": 0.85,
		"optuna_time": 0.75,
		"optuna_best_params": {"learning_rate": 0.03},
		"optuna_trials": [
			{
				"trial_number": 1,
				"state": "COMPLETE",
				"status": "completed",
				"score": 0.85,
				"duration": 0.2,
				"params": {"learning_rate": 0.03},
				"validation_scores": {
					"low": 0.81,
					"medium": 0.83,
					"high": 0.85,
				},
				"stage_durations": {"low": 0.04, "medium": 0.08, "high": 0.16},
				"promotion_decisions": {
					"low": "promoted_to_medium",
					"medium": "promoted_to_high",
				},
				"stage_history": [
					{
						"trial_number": 1,
						"model_family": "lightgbm",
						"task_type": "classification",
						"fidelity": "low",
						"resource": {
							"parameter": "n_estimators",
							"allocated": 50,
							"maximum": 200,
						},
						"validation_score": 0.81,
						"quality_metric": "accuracy",
						"energy_wh": 0.12,
						"energy_status": "calculated",
						"energy_source": "windows_emi_v2",
						"energy_scope": "Intel RAPL package domain",
						"energy_method": "validated package counter delta converted to Wh",
						"energy_measurement_type": "measured",
						"measurement_boundary": "one fidelity stage",
						"data_split_id": "sha256:iris-fixed-split",
						"promotion_decision": "promoted_to_medium",
						"potential_full_fidelity_resource": 200,
						"actual_resource_consumed": 50,
						"resource_saved": 150,
					},
					{
						"fidelity": "medium",
						"promotion_decision": "promoted_to_high",
						"potential_full_fidelity_resource": 200,
						"actual_resource_consumed": 100,
						"resource_saved": 100,
					},
					{
						"fidelity": "high",
						"promotion_decision": "completed_at_high",
						"potential_full_fidelity_resource": 200,
						"actual_resource_consumed": 200,
						"resource_saved": 0,
					},
				],
			},
			{
				"trial_number": 0,
				"state": "PRUNED",
				"status": "pruned",
				"score": None,
				"duration": 0.1,
				"params": {"learning_rate": 0.05},
				"fidelity_reached": "low",
				"validation_scores": {"low": 0.2},
				"promotion_decision": "stopped_below_low_median",
				"stop_reason": "below_low_median",
				"promotion_decisions": {
					"low": "stopped_below_low_median",
				},
				"stage_history": [
					{
						"fidelity": "low",
						"promotion_decision": "stopped_below_low_median",
						"potential_full_fidelity_resource": 100,
						"actual_resource_consumed": 25,
						"resource_saved": 75,
					},
				],
			}
		],
	}

	log_mlflow_run(
		dataset_name="iris",
		target_column="target",
		result=result,
		experiment_id="EXP-OPTUNA",
		timestamp="2026-10-26T10:00:00+05:30",
		random_seed=42,
		time_budget=6,
	)

	experiment = mlflow.get_experiment_by_name("BudgetAwareAutoML tests")
	assert experiment is not None
	run_id = str(mlflow.search_runs(experiment_ids=[experiment.experiment_id]).iloc[0]["run_id"])
	run = mlflow.get_run(run_id)
	assert run.data.params["optuna_status"] == "completed"
	assert run.data.params["optuna_model_family"] == "lightgbm"
	assert run.data.params["optuna_model_name"] == "lgbm"
	assert run.data.params["flaml_selected_model"] == "lgbm"
	assert run.data.params["flaml_selected_model_family"] == "lightgbm"
	assert run.data.params["final_model_family"] == "lightgbm"
	assert run.data.params["final_model_name"] == "lgbm"
	assert run.data.params["final_model_source"] == "optuna"
	assert run.data.params["optuna_best_param_learning_rate"] == "0.03"
	assert run.data.params["final_model_param_max_depth"] == "5"
	assert run.data.params["optuna_best_trial"] == "1"
	assert run.data.metrics["optuna_best_score"] == pytest.approx(0.85)
	assert run.data.metrics["validation_score"] == pytest.approx(0.88)
	assert run.data.metrics["final_refit_validation_score"] == pytest.approx(0.88)
	assert run.data.metrics["pareto_selected_validation_score"] == pytest.approx(
		0.85
	)
	assert run.data.metrics["flaml_selection_score"] == pytest.approx(0.82)
	assert run.data.metrics["optuna_time"] == pytest.approx(0.75)
	assert run.data.metrics["optuna_trial_count"] == 2
	assert run.data.metrics["optuna_n_trials"] == 2
	assert run.data.metrics["optuna_completed_trials"] == 1
	assert run.data.metrics["optuna_failed_trials"] == 0
	assert run.data.metrics["optuna_pruned_trials"] == 1
	assert run.data.params["multi_fidelity_enabled"] == "True"
	assert run.data.params["fidelity_strategy"] == "successive_halving_median"
	assert run.data.params["budget_status"] == "fit_completed_after_deadline"
	assert run.data.params["budget_exceeded"] == "True"
	assert run.data.params["budget_exceeded_reason"] == "The synchronous fit finished late."
	assert run.data.params["optuna_budget_status"] == "fit_completed_after_optuna_deadline"
	assert run.data.params["optuna_budget_exceeded"] == "True"
	assert run.data.params["optuna_budget_exceeded_reason"] == (
		"An Optuna fidelity-stage operation crossed the Optuna deadline."
	)
	assert run.data.params["optuna_trial_limit"] == "20"
	assert run.data.params["optuna_requested_trial_limit"] == "20"
	assert run.data.params["optuna_stop_reason"] == (
		"insufficient_safe_time_for_next_candidate"
	)
	assert run.data.metrics["multifidelity_trial_count"] == 2
	assert run.data.metrics["multifidelity_completed_trials"] == 1
	assert run.data.metrics["multifidelity_low_evaluations"] == 2
	assert run.data.metrics["multifidelity_medium_evaluations"] == 1
	assert run.data.metrics["multifidelity_high_evaluations"] == 1
	assert run.data.metrics["multifidelity_stopped_candidates"] == 1
	assert run.data.metrics["multifidelity_promoted_candidates"] == 1
	assert run.data.metrics["multifidelity_candidate_stop_rate"] == pytest.approx(0.5)
	assert run.data.metrics["multifidelity_estimated_resource_saved"] == 325
	assert run.data.metrics["multifidelity_actual_resource_consumed"] == 375
	assert run.data.metrics["multifidelity_potential_full_fidelity_resource"] == 700
	assert run.data.metrics["multifidelity_resource_avoidance_rate"] == pytest.approx(
		325 / 700
	)

	client = mlflow.MlflowClient()
	trial_path = client.download_artifacts(run_id, "optuna/trial_history.json")
	multifidelity_path = client.download_artifacts(
		run_id,
		"optuna/multifidelity_trial_history.json",
	)
	params_path = client.download_artifacts(run_id, "optuna/best_parameters.json")
	summary_path = client.download_artifacts(run_id, "optuna/summary.json")
	model_metadata_path = client.download_artifacts(
		run_id,
		"model/final_model_metadata.json",
	)
	assert json.loads(Path(trial_path).read_text(encoding="utf-8")) == result["optuna_trials"]
	serialized_low_stage = json.loads(
		Path(trial_path).read_text(encoding="utf-8")
	)[0]["stage_history"][0]
	assert serialized_low_stage["energy_wh"] == 0.12
	assert serialized_low_stage["energy_status"] == "calculated"
	assert serialized_low_stage["energy_measurement_type"] == "measured"
	assert serialized_low_stage["energy_source"] == "windows_emi_v2"
	assert serialized_low_stage["energy_scope"] == "Intel RAPL package domain"
	assert serialized_low_stage["energy_method"] == (
		"validated package counter delta converted to Wh"
	)
	assert serialized_low_stage["fidelity"] == "low"
	assert serialized_low_stage["quality_metric"] == "accuracy"
	assert serialized_low_stage["measurement_boundary"] == "one fidelity stage"
	assert serialized_low_stage["data_split_id"] == "sha256:iris-fixed-split"
	assert (
		json.loads(Path(multifidelity_path).read_text(encoding="utf-8"))
		== result["optuna_trials"]
	)
	assert json.loads(Path(params_path).read_text(encoding="utf-8")) == result["optuna_best_params"]
	summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
	assert summary["best_trial"] == 1
	assert summary["n_trials"] == 2
	assert summary["trial_limit"] == 20
	assert summary["requested_trial_limit"] == 20
	assert summary["stop_reason"] == "insufficient_safe_time_for_next_candidate"
	assert summary["completed_trials"] == 1
	assert summary["failed_trials"] == 0
	assert summary["promotion_policy"] == "median_with_tolerance"
	assert summary["promotion_tolerance"] == 1e-8
	assert summary["minimum_comparison_count"] == 1
	assert summary["multi_fidelity_summary"]["multifidelity_stopped_candidates"] == 1
	assert summary["multi_fidelity_summary"]["multifidelity_promoted_candidates"] == 1
	assert summary["multi_fidelity_summary"]["multifidelity_estimated_resource_saved"] == 325
	assert json.loads(Path(model_metadata_path).read_text(encoding="utf-8")) == {
		"flaml_selected_model": "lgbm",
		"final_model_family": "lightgbm",
		"final_model_name": "lgbm",
		"flaml_selected_model_family": "lightgbm",
		"final_model_source": "optuna",
		"flaml_validation_score": 0.82,
		"final_refit_validation_score": 0.88,
		"optuna_validation_score": 0.85,
		"final_model_params": {"learning_rate": 0.03, "max_depth": 5},
		"final_selection_method": "pareto",
		"final_selection_objectives": ["validation_accuracy", "energy_wh"],
		"pareto_frontier_size": 1,
		"pareto_candidate_count": 1,
		"pareto_excluded_candidate_count": 0,
		"pareto_selected_trial": 1,
		"pareto_selected_model_family": "lightgbm",
		"pareto_selected_validation_score": 0.85,
		"pareto_selected_energy_wh": 0.2,
		"pareto_selected_energy_status": "measured",
		"pareto_selected_energy_source": "windows_emi_v2",
		"pareto_selected_energy_scope": "Intel RAPL package domain",
		"pareto_selected_energy_method": "validated package counter delta converted to Wh",
		"pareto_selected_fidelity": "high",
		"pareto_selected_resource": {"parameter": "n_estimators", "allocated": 200},
	}
	pareto_path = client.download_artifacts(run_id, "pareto/analysis.json")
	assert json.loads(Path(pareto_path).read_text(encoding="utf-8")) == {
		"eligible_count": 1,
		"frontier_size": 1,
	}
