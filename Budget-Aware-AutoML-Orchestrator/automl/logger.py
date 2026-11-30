"""Persist AutoML experiment results as CSV records."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re
from typing import Any, Mapping
from zoneinfo import ZoneInfo

import pandas as pd

from automl.research_context import ResearchExecutionContext


class ExperimentLogger:
	"""Append AutoML experiment results to a CSV log."""

	DEFAULT_LOG_PATH = Path(__file__).resolve().parent.parent / "reports" / "experiment_log.csv"
	FIELDS = [
		"experiment_id",
		"timestamp",
		"dataset_name",
		"target_column",
		"task_type",
		"requested_task_type",
		"resolved_task_type",
		"dataset_hash",
		"best_model_name",
		"flaml_selected_model_family",
		"final_model_family",
		"final_model_source",
		"score",
		"validation_score",
		"final_refit_validation_score",
		"pareto_selected_validation_score",
		"validation_metric",
		"test_score",
		"test_metric",
		"search_time",
		"training_time",
		"training_compute_time",
		"final_training_time",
		"end_to_end_elapsed_time",
		"final_training_reserve_seconds",
		"budget_status",
		"budget_exceeded",
		"final_selection_method",
		"selected_trial",
		"selected_fidelity",
		"energy_wh",
		"energy_unit",
		"energy_status",
		"energy_source",
		"energy_scope",
		"energy_method",
		"carbon_gco2e",
		"carbon_unit",
		"carbon_status",
		"carbon_intensity_value",
		"carbon_intensity_unit",
		"carbon_intensity_gco2e_per_kwh",
		"carbon_intensity_source",
		"carbon_intensity_region",
		"carbon_calculation_method",
		"carbon_underlying_energy_status",
		"carbon_underlying_energy_source",
		"carbon_unavailable_reason",
		"cpu_usage",
		"ram_usage",
		"train_samples",
		"validation_samples",
		"test_samples",
		"random_seed",
		"time_budget",
		"metric_used",
	]

	def __init__(
		self,
		log_path: str | Path | None = None,
		*,
		research_context: ResearchExecutionContext | None = None,
	) -> None:
		"""Create a logger using the project report directory by default."""
		self.research_context = research_context
		if research_context is not None and log_path is not None:
			raise ValueError("Research logging cannot use an application CSV path")
		self.log_path = (
			Path(log_path)
			if log_path is not None
			else self.DEFAULT_LOG_PATH
		)
		self._last_experiment_id = ""
		self._last_timestamp = ""

	def log_experiment(
		self,
		dataset_name: str,
		target_column: str,
		result: Mapping[str, Any],
		random_seed: int = 42,
		time_budget: int = 30,
		experiment_id: str | None = None,
	) -> Path:
		"""Save one experiment result and return the CSV path."""
		required_result_fields = {
			"task_type",
			"best_model_name",
			"score",
			"search_time",
			"training_time",
			"cpu_usage",
			"ram_usage",
			"train_samples",
			"validation_samples",
			"test_samples",
		}
		missing_fields = required_result_fields.difference(result)
		if missing_fields:
			raise ValueError(f"Experiment result is missing fields: {sorted(missing_fields)}")

		if self.research_context is not None:
			timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
			self._last_experiment_id = experiment_id or (
				f"{self.research_context.condition_id}-"
				f"{self.research_context.attempt_id}"
			)
			self._last_timestamp = timestamp
			self.research_context.write_json(
				self.research_context.condition_output_dir / "result.json",
				{
					"study_id": self.research_context.study_id,
					"condition_id": self.research_context.condition_id,
					"attempt_id": self.research_context.attempt_id,
					"method": self.research_context.method,
					"dataset_name": dataset_name,
					"target_column": target_column,
					"experiment_id": self._last_experiment_id,
					"timestamp": timestamp,
					"result": dict(result),
				},
			)
			return (
				self.research_context.condition_output_dir / "result.json"
			)
		self._next_experiment_id()
		if experiment_id is not None:
			self._last_experiment_id = experiment_id
		experiment_id = self._last_experiment_id
		timestamp = self._last_timestamp
		metric_used = result.get(
			"metric_used",
			"accuracy" if result["task_type"] == "classification" else "r2",
		)
		telemetry = result.get("resource_telemetry")
		if isinstance(telemetry, Mapping):
			telemetry_record = telemetry
		else:
			telemetry_record = {
				field: getattr(telemetry, field, None)
				for field in (
					"energy_wh",
					"energy_status",
					"energy_source",
				)
			}
		carbon = result.get("carbon")
		run_carbon = (
			carbon.get("run_level", {})
			if isinstance(carbon, Mapping)
			else {}
		)
		if not isinstance(run_carbon, Mapping):
			run_carbon = {}
		record = {
			"experiment_id": experiment_id,
			"timestamp": timestamp,
			"dataset_name": dataset_name,
			"target_column": target_column,
			**{field: result[field] for field in required_result_fields},
			"requested_task_type": result.get(
				"requested_task_type",
				result["task_type"],
			),
			"resolved_task_type": result.get(
				"resolved_task_type",
				result["task_type"],
			),
			"dataset_hash": result.get("dataset_hash"),
			"flaml_selected_model_family": result.get(
				"flaml_selected_model_family"
			),
			"final_model_family": result.get("final_model_family"),
			"final_model_source": result.get("final_model_source"),
			"validation_score": result.get("validation_score"),
			"final_refit_validation_score": result.get(
				"final_refit_validation_score"
			),
			"pareto_selected_validation_score": result.get(
				"pareto_selected_validation_score"
			),
			"validation_metric": result.get("validation_metric"),
			"test_score": result.get("test_score", result.get("score")),
			"test_metric": result.get("test_metric", metric_used),
			"training_compute_time": result.get("training_compute_time"),
			"final_training_time": result.get("final_training_time"),
			"end_to_end_elapsed_time": result.get("end_to_end_elapsed_time"),
			"final_training_reserve_seconds": result.get(
				"final_training_reserve_seconds"
			),
			"budget_status": result.get("budget_status"),
			"budget_exceeded": result.get("budget_exceeded"),
			"final_selection_method": result.get("final_selection_method"),
			"selected_trial": result.get("pareto_selected_trial"),
			"selected_fidelity": result.get("pareto_selected_fidelity"),
			"energy_wh": telemetry_record.get("energy_wh"),
			"energy_unit": "Wh",
			"energy_status": telemetry_record.get(
				"energy_status",
				"unavailable",
			),
			"energy_source": telemetry_record.get("energy_source", "none"),
			"energy_scope": telemetry_record.get("energy_scope", "unavailable"),
			"energy_method": telemetry_record.get("energy_method", "unavailable"),
			"carbon_gco2e": run_carbon.get("carbon_gco2e"),
			"carbon_unit": run_carbon.get("carbon_unit", "gCO2e"),
			"carbon_status": run_carbon.get("carbon_status", "unavailable"),
			"carbon_intensity_value": run_carbon.get(
				"carbon_intensity_value"
			),
			"carbon_intensity_unit": run_carbon.get("carbon_intensity_unit"),
			"carbon_intensity_gco2e_per_kwh": run_carbon.get(
				"carbon_intensity_gco2e_per_kwh"
			),
			"carbon_intensity_source": run_carbon.get(
				"carbon_intensity_source"
			),
			"carbon_intensity_region": run_carbon.get(
				"carbon_intensity_region"
			),
			"carbon_calculation_method": run_carbon.get(
				"calculation_method"
			),
			"carbon_underlying_energy_status": run_carbon.get(
				"energy_status",
				"unavailable",
			),
			"carbon_underlying_energy_source": run_carbon.get(
				"energy_source",
				"none",
			),
			"carbon_unavailable_reason": run_carbon.get(
				"unavailable_reason"
			),
			"random_seed": random_seed,
			"time_budget": time_budget,
			"metric_used": metric_used,
		}
		new_record = pd.DataFrame([record], columns=self.FIELDS)

		self.log_path.parent.mkdir(parents=True, exist_ok=True)
		if self.log_path.exists():
			existing_records = pd.read_csv(self.log_path)
			if "experiment_id" not in existing_records:
				existing_records.insert(
					0,
					"experiment_id",
					[f"EXP-{index:04d}" for index in range(1, len(existing_records) + 1)],
				)
			for field in self.FIELDS:
				if field not in existing_records:
					existing_records[field] = pd.NA
			all_records = pd.concat(
				[existing_records.reindex(columns=self.FIELDS), new_record],
				ignore_index=True,
			)
		else:
			all_records = new_record

		all_records.to_csv(self.log_path, index=False)
		return self.log_path

	@property
	def last_experiment_id(self) -> str:
		"""Return the most recently generated experiment ID."""
		return self._last_experiment_id

	@property
	def last_timestamp(self) -> str:
		"""Return the timestamp from the most recently logged experiment."""
		return self._last_timestamp

	def _next_experiment_id(self) -> str:
		"""Generate the next sequential experiment ID from the existing log."""
		last_number = 0
		if self.log_path.exists():
			existing_records = pd.read_csv(self.log_path)
			if "experiment_id" in existing_records:
				for value in existing_records["experiment_id"].dropna():
					match = re.fullmatch(r"EXP-(\d+)", str(value))
					if match:
						last_number = max(last_number, int(match.group(1)))
				if last_number == 0:
					last_number = len(existing_records)
			else:
				last_number = len(existing_records)

		self._last_experiment_id = f"EXP-{last_number + 1:04d}"
		self._last_timestamp = datetime.now(ZoneInfo("Asia/Kolkata")).isoformat()
		return self._last_experiment_id
