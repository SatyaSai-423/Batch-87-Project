"""Generate human-readable text reports from saved research study artifacts."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from typing import Any


_MODE_ALIASES = {
	"baseline": "baseline",
	"proposed": "proposed",
	"contribution": "proposed",
}
_DATASET_DISPLAY_NAMES = {
	"adult_income": "Adult Income",
	"auto_mpg": "Auto MPG",
	"california_housing": "California Housing",
	"iris": "Iris",
}
_VALID_MEASUREMENT_STATUSES = {"measured", "calculated", "estimated"}


def _mapping(value: Any) -> dict[str, Any]:
	return value if isinstance(value, dict) else {}


def _read_json(path: Path, issues: list[str]) -> dict[str, Any] | None:
	if not path.is_file():
		return None
	try:
		document = json.loads(path.read_text(encoding="utf-8"))
	except (OSError, UnicodeError, json.JSONDecodeError) as error:
		issues.append(f"{path.name} could not be read: {error}")
		return None
	return document if isinstance(document, dict) else None


def _mode(value: Any) -> str | None:
	if not isinstance(value, str):
		return None
	return _MODE_ALIASES.get(value.strip().lower())


def _number(value: Any) -> float | int | None:
	if isinstance(value, bool) or not isinstance(value, (int, float)):
		return None
	if not math.isfinite(value):
		return None
	return value


def _number_text(value: Any, unit: str = "") -> str:
	number = _number(value)
	if number is None:
		return "N/A"
	text = repr(number)
	return f"{text} {unit}".strip()


def _first_value(*values: Any) -> Any:
	for value in values:
		if value is not None and value != "":
			return value
	return None


def _dataset_display_name(value: str) -> str:
	labels: list[str] = []
	for item in value.split("; "):
		key = Path(item).stem.lower().replace("-", "_").replace(" ", "_")
		labels.append(
			_DATASET_DISPLAY_NAMES.get(
				key,
				" ".join(word.capitalize() for word in key.split("_")),
			)
		)
	return "; ".join(labels)


def _metric_text(result: dict[str, Any], kind: str) -> str:
	score = _number(result.get(f"{kind}_score"))
	if score is None:
		return "N/A"
	metric = _first_value(
		result.get(f"{kind}_metric"),
		result.get("metric_used"),
	)
	if metric:
		return f"{_number_text(score)} ({metric})"
	return _number_text(score)


def _safe_artifact_path(study_dir: Path, relative_path: Any) -> Path | None:
	if not isinstance(relative_path, str) or not relative_path.strip():
		return None
	candidate = (study_dir / relative_path.replace("\\", os.sep)).resolve()
	try:
		candidate.relative_to(study_dir.resolve())
	except ValueError:
		return None
	return candidate


def _result_from_document(document: dict[str, Any] | None) -> dict[str, Any] | None:
	if document is None:
		return None
	result = document.get("result")
	if isinstance(result, dict):
		return result
	trainer_result = document.get("trainer_result")
	if isinstance(trainer_result, dict):
		return trainer_result
	return document


def _condition_result(
	study_dir: Path,
	condition_id: str | None,
	attempt: dict[str, Any] | None,
	issues: list[str],
) -> dict[str, Any] | None:
	candidates: list[Path] = []
	if condition_id:
		candidates.append(study_dir / "conditions" / condition_id / "result.json")
	if attempt:
		result_path = _safe_artifact_path(study_dir, attempt.get("result_path"))
		if result_path is not None:
			candidates.append(result_path)
		attempt_dir = _safe_artifact_path(study_dir, attempt.get("attempt_output"))
		if attempt_dir is not None:
			candidates.append(attempt_dir / "result.json")

	for path in candidates:
		if path.is_file():
			result = _result_from_document(_read_json(path, issues))
			if result is not None:
				return result
	if attempt:
		result = attempt.get("result")
		if isinstance(result, dict):
			return result
		trainer_result = attempt.get("trainer_result")
		if isinstance(trainer_result, dict):
			return trainer_result
	return None


def _attempt_order(attempt: dict[str, Any], index: int) -> tuple[float, int]:
	order = _number(attempt.get("execution_order"))
	return (float(order) if order is not None else float(index), index)


def _status_text(
	attempt: dict[str, Any] | None,
	result: dict[str, Any] | None,
	manifest_status: Any,
	has_result_file: bool,
) -> tuple[str, str | None]:
	if attempt is None:
		if has_result_file or result is not None:
			return "Result saved; status not recorded", None
		if isinstance(manifest_status, str):
			manifest_state = manifest_status.lower()
			if manifest_state == "running":
				return "Not started", None
			if manifest_state == "failed":
				return "Failed (study manifest status: failed)", None
			if manifest_state == "interrupted":
				return "Interrupted (study manifest status: interrupted)", None
		return "No attempt recorded", None

	raw_status = str(attempt.get("status", "")).strip()
	status_key = raw_status.lower()
	failure = _mapping(attempt.get("failure"))
	reason = _first_value(
		failure.get("reason"),
		failure.get("message"),
		attempt.get("failure_reason"),
		attempt.get("interruption_reason"),
	)
	if status_key in {"completed", "success", "succeeded"}:
		status = "Completed"
	elif status_key in {"failed", "failure", "error"}:
		status = "Failed"
		reason = reason or "Failure reason not recorded"
	elif status_key in {"running", "pending", "interrupted"}:
		status = status_key.capitalize()
	else:
		status = raw_status or "Status not recorded"

	if status == "Completed" and result is not None:
		budget_exceeded = result.get("budget_exceeded")
		budget_status = str(result.get("budget_status", "")).lower()
		if budget_exceeded is True or budget_status in {
			"exceeded",
			"overrun",
			"over_budget",
		}:
			status = "Completed (budget exceeded)"
		elif budget_exceeded is False and budget_status in {
			"within_budget",
			"within budget",
		}:
			status = "Completed (within configured budget)"
	return status, str(reason) if reason else None


def _measurement_values(result: dict[str, Any] | None) -> dict[str, Any]:
	result = result or {}
	telemetry = _mapping(result.get("resource_telemetry"))
	carbon = _mapping(result.get("carbon"))
	run_level = _mapping(carbon.get("run_level"))

	energy_value = _number(telemetry.get("energy_wh"))
	energy_status = telemetry.get("energy_status")
	energy_source = telemetry.get("energy_source")
	energy_scope = telemetry.get("energy_scope")
	telemetry_energy_is_usable = bool(
		energy_value is not None
		and isinstance(energy_status, str)
		and energy_status.lower() in _VALID_MEASUREMENT_STATUSES
		and not (
			isinstance(energy_scope, str)
			and "candidate" in energy_scope.lower()
		)
	)
	if not telemetry_energy_is_usable:
		energy_value = _number(run_level.get("energy_value"))
		energy_status = run_level.get("energy_status")
		energy_source = run_level.get("energy_source")
		energy_scope = run_level.get("energy_scope")

	if (
		not isinstance(energy_status, str)
		or energy_status.lower() not in _VALID_MEASUREMENT_STATUSES
		or (
			isinstance(energy_scope, str)
			and "candidate" in energy_scope.lower()
		)
	):
		energy_value = None

	carbon_value = _number(run_level.get("carbon_gco2e"))
	carbon_status = run_level.get("carbon_status")
	carbon_scope = str(run_level.get("carbon_scope", "")).lower()
	if (
		not isinstance(carbon_status, str)
		or carbon_status.lower() not in _VALID_MEASUREMENT_STATUSES
		or carbon_scope not in {"run_level", "run-level", "whole_run", "whole-run"}
	):
		carbon_value = None

	intensity = _number(
		_first_value(
			run_level.get("carbon_intensity_gco2e_per_kwh"),
			telemetry.get("carbon_intensity_gco2e_per_kwh"),
		)
	)
	return {
		"energy_value": energy_value,
		"energy_status": energy_status,
		"energy_source": energy_source,
		"energy_scope": energy_scope,
		"energy_reason": telemetry.get("energy_unavailable_reason"),
		"carbon_value": carbon_value,
		"carbon_status": carbon_status,
		"carbon_scope": run_level.get("carbon_scope"),
		"carbon_reason": run_level.get("unavailable_reason"),
		"carbon_intensity": intensity,
		"carbon_intensity_unit": _first_value(
			run_level.get("carbon_intensity_unit"),
			telemetry.get("carbon_intensity_unit"),
		),
		"carbon_intensity_source": _first_value(
			run_level.get("carbon_intensity_source"),
			telemetry.get("carbon_intensity_source"),
		),
		"carbon_intensity_region": _first_value(
			run_level.get("carbon_intensity_region"),
			telemetry.get("carbon_intensity_region"),
		),
	}


def _load_study(study_dir: Path, issues: list[str]) -> dict[str, Any]:
	manifest = _read_json(study_dir / "experiment_manifest.json", issues) or {}
	journal = _read_json(study_dir / "attempts.json", issues) or {}
	if not (study_dir / "attempts.json").is_file():
		issues.append("attempts.json was not found")
	manifest_conditions = [
		condition
		for condition in manifest.get("conditions", [])
		if isinstance(condition, dict)
	]
	attempts = [
		attempt
		for attempt in journal.get("attempts", [])
		if isinstance(attempt, dict)
	]

	condition_by_id = {
		str(condition.get("condition_id")): condition
		for condition in manifest_conditions
		if condition.get("condition_id") is not None
	}
	for attempt in attempts:
		condition_id = attempt.get("condition_id")
		if condition_id is not None:
			condition_by_id.setdefault(str(condition_id), attempt)

	selected: dict[str, tuple[dict[str, Any], dict[str, Any] | None]] = {}
	grouped_attempts: dict[str, list[tuple[int, dict[str, Any]]]] = {}
	for index, attempt in enumerate(attempts):
		mode = _mode(attempt.get("mode"))
		if mode:
			grouped_attempts.setdefault(mode, []).append((index, attempt))
	for mode in ("baseline", "proposed"):
		mode_attempts = grouped_attempts.get(mode, [])
		if mode_attempts:
			_, latest = max(
				mode_attempts,
				key=lambda entry: _attempt_order(entry[1], entry[0]),
			)
			condition_id = latest.get("condition_id")
			metadata = condition_by_id.get(str(condition_id), latest)
			selected[mode] = (metadata, latest)
			continue
		condition = next(
			(
				item
				for item in manifest_conditions
				if _mode(item.get("mode")) == mode
			),
			None,
		)
		if condition is not None:
			selected[mode] = (condition, None)

	conditions: dict[str, dict[str, Any]] = {}
	for mode in ("baseline", "proposed"):
		metadata, attempt = selected.get(mode, ({}, None))
		condition_id_value = _first_value(
			metadata.get("condition_id"),
			attempt.get("condition_id") if attempt else None,
		)
		condition_id = str(condition_id_value) if condition_id_value else None
		result = _condition_result(study_dir, condition_id, attempt, issues)
		has_result_file = bool(
			condition_id
			and (study_dir / "conditions" / condition_id / "result.json").is_file()
		)
		status, reason = _status_text(
			attempt,
			result,
			manifest.get("status"),
			has_result_file,
		)
		conditions[mode] = {
			"metadata": metadata,
			"attempt": attempt,
			"result": result,
			"status": status,
			"reason": reason,
			"measurements": _measurement_values(result),
		}

	return {
		"manifest": manifest,
		"journal": journal,
		"conditions": conditions,
	}


def _unique_metadata_value(
	conditions: dict[str, dict[str, Any]],
	keys: tuple[str, ...],
	*,
	unit: str = "",
) -> str:
	values: list[str] = []
	for mode in ("baseline", "proposed"):
		condition = conditions[mode]
		metadata = condition["metadata"]
		result = condition["result"] or {}
		attempt = condition["attempt"] or {}
		value = _first_value(
			*(metadata.get(key) for key in keys),
			*(attempt.get(key) for key in keys),
			*(result.get(key) for key in keys),
		)
		if value is None:
			continue
		text = str(value)
		if unit:
			text = f"{text} {unit}"
		if text not in values:
			values.append(text)
	return "; ".join(values) if values else "N/A"


def _condition_lines(label: str, condition: dict[str, Any]) -> list[str]:
	result = condition["result"] or {}
	measurements = condition["measurements"]
	status = condition["status"]
	if condition["reason"]:
		status = f"{status}; reason: {condition['reason']}"

	model = _first_value(
		result.get("final_model_name"),
		result.get("best_model_name"),
		result.get("final_model_family"),
	)
	model_text = str(model) if model else "N/A"
	validation_metric = _first_value(
		result.get("validation_metric"),
		result.get("metric_used"),
	)
	test_metric = _first_value(result.get("test_metric"), result.get("metric_used"))
	validation = _metric_text(result, "validation")
	test = _metric_text(result, "test")
	if validation_metric and validation != "N/A" and "(" not in validation:
		validation = f"{validation} ({validation_metric})"
	if test_metric and test != "N/A" and "(" not in test:
		test = f"{test} ({test_metric})"

	optuna_value = (
		"N/A (not applicable)"
		if label == "BASELINE"
		else _number_text(result.get("optuna_time"), "seconds")
	)
	energy_value = measurements["energy_value"]
	carbon_value = measurements["carbon_value"]
	energy_text = (
		f"{_number_text(energy_value, 'Wh')} [{measurements['energy_status']}]"
		if energy_value is not None
		else "N/A"
	)
	carbon_text = (
		f"{_number_text(carbon_value, 'gCO2e')} [{measurements['carbon_status']}]"
		if carbon_value is not None
		else "N/A"
	)

	return [
		f"-------------------- {label} --------------------",
		f"Experiment Status: {status}",
		f"Selected Model: {model_text}",
		f"Validation Score: {validation}",
		f"Test Score: {test}",
		f"FLAML Search Time: {_number_text(_first_value(result.get('flaml_search_time'), result.get('search_time')), 'seconds')}",
		f"Optuna Tuning Time: {optuna_value}",
		f"Training Compute Time: {_number_text(_first_value(result.get('training_compute_time'), result.get('training_time')), 'seconds')}",
		f"Final Refit Time: {_number_text(result.get('final_training_time'), 'seconds')}",
		f"Total Elapsed Time: {_number_text(_first_value(result.get('total_elapsed_time'), result.get('end_to_end_elapsed_time')), 'seconds')}",
		f"Whole-Run Energy: {energy_text}",
		f"Estimated Carbon Emissions: {carbon_text}",
		f"Energy Source: {measurements['energy_source'] or 'N/A'}",
	]


def _difference(
	baseline: Any,
	proposed: Any,
	unit: str,
	*,
	compatible: bool = True,
) -> str:
	left = _number(baseline)
	right = _number(proposed)
	if left is None or right is None:
		return "N/A (one or both values were not recorded)"
	if not compatible:
		return "N/A (measurement metadata is not comparable)"
	value = right - left
	return f"{_number_text(value, unit)} (Proposed - Baseline)"


def _energy_comparable(
	baseline: dict[str, Any],
	proposed: dict[str, Any],
) -> bool:
	return bool(
		baseline["energy_value"] is not None
		and proposed["energy_value"] is not None
		and baseline["energy_source"]
		and baseline["energy_source"] == proposed["energy_source"]
		and baseline["energy_scope"]
		and baseline["energy_scope"] == proposed["energy_scope"]
	)


def _carbon_comparable(
	baseline: dict[str, Any],
	proposed: dict[str, Any],
) -> bool:
	return bool(
		baseline["carbon_value"] is not None
		and proposed["carbon_value"] is not None
		and baseline["carbon_intensity"] is not None
		and baseline["carbon_intensity"] == proposed["carbon_intensity"]
		and baseline["carbon_intensity_unit"]
		and baseline["carbon_intensity_source"]
		and baseline["carbon_intensity_region"]
		and baseline["carbon_intensity_unit"]
		== proposed["carbon_intensity_unit"]
		and baseline["carbon_intensity_source"]
		== proposed["carbon_intensity_source"]
		and baseline["carbon_intensity_region"]
		== proposed["carbon_intensity_region"]
	)


def render_report(study_dir: Path) -> str:
	issues: list[str] = []
	study = _load_study(study_dir, issues)
	manifest = study["manifest"]
	conditions = study["conditions"]
	baseline = conditions["baseline"]
	proposed = conditions["proposed"]
	baseline_result = baseline["result"] or {}
	proposed_result = proposed["result"] or {}
	baseline_measurements = baseline["measurements"]
	proposed_measurements = proposed["measurements"]

	dataset = _unique_metadata_value(
		conditions,
		("dataset_name", "dataset_filename"),
	)
	if dataset != "N/A":
		dataset = _dataset_display_name(dataset)
	seed = _unique_metadata_value(conditions, ("seed",))
	budget = _unique_metadata_value(
		conditions,
		("requested_training_budget_seconds", "time_budget", "total_budget"),
		unit="seconds per condition",
	)
	task_type = _unique_metadata_value(
		conditions,
		("task_type", "resolved_task_type"),
	)
	execution_date = _first_value(
		manifest.get("completed_at"),
		manifest.get("created_at"),
	)

	test_metric_baseline = _first_value(
		baseline_result.get("test_metric"),
		baseline_result.get("metric_used"),
	)
	test_metric_proposed = _first_value(
		proposed_result.get("test_metric"),
		proposed_result.get("metric_used"),
	)
	test_compatible = bool(
		test_metric_baseline
		and test_metric_proposed
		and str(test_metric_baseline).lower() == str(test_metric_proposed).lower()
	)
	test_difference = _difference(
		baseline_result.get("test_score"),
		proposed_result.get("test_score"),
		"score units",
		compatible=test_compatible,
	)
	elapsed_difference = _difference(
		_first_value(
			baseline_result.get("total_elapsed_time"),
			baseline_result.get("end_to_end_elapsed_time"),
		),
		_first_value(
			proposed_result.get("total_elapsed_time"),
			proposed_result.get("end_to_end_elapsed_time"),
		),
		"seconds",
	)
	energy_difference = _difference(
		baseline_measurements["energy_value"],
		proposed_measurements["energy_value"],
		"Wh",
		compatible=_energy_comparable(
			baseline_measurements,
			proposed_measurements,
		),
	)
	carbon_difference = _difference(
		baseline_measurements["carbon_value"],
		proposed_measurements["carbon_value"],
		"gCO2e",
		compatible=_carbon_comparable(
			baseline_measurements,
			proposed_measurements,
		),
	)

	lines = [
		"============================================================",
		"BUDGET-AWARE AUTOML ORCHESTRATOR",
		"BASELINE VS PROPOSED EXPERIMENT REPORT",
		"============================================================",
		"",
		f"Experiment ID: {study_dir.name}",
		f"Dataset: {dataset}",
		f"Seed: {seed}",
		f"Configured Budget: {budget}",
		f"Task Type: {task_type}",
		f"Execution Date: {execution_date or 'N/A'}",
		"",
		*_condition_lines("BASELINE", baseline),
		"",
		*_condition_lines("PROPOSED", proposed),
		"",
		"-------------------- COMPARISON --------------------",
		f"Test Performance Difference: {test_difference}",
		f"Elapsed Time Difference: {elapsed_difference}",
		f"Energy Difference: {energy_difference}",
		f"Carbon Emissions Difference: {carbon_difference}",
		"",
		"-------------------- INTERPRETATION --------------------",
		(
			"Differences are reported as Proposed minus Baseline; a positive "
			"elapsed-time/resource difference means the Proposed condition used more."
		),
		(
			f"Budget outcome: Baseline = {baseline['status']}; "
			f"Proposed = {proposed['status']}."
		),
		"No overall winner is declared automatically; evaluate performance and resource trade-offs separately.",
		"",
		"-------------------- MEASUREMENT NOTES --------------------",
		"Whole-run energy is read from saved resource_telemetry.energy_wh, or from the run-level carbon energy record when needed.",
		"Carbon emissions are read only from carbon.run_level and retain its recorded calculation status and factor metadata.",
		"Candidate-stage Optuna energy/carbon and final-refit energy are not used in whole-run report fields or comparisons.",
		"Source artifacts: experiment_manifest.json, attempts.json, and saved condition result.json or inline trainer_result records.",
		f"Baseline energy scope: {baseline_measurements['energy_scope'] or 'Not recorded'}",
		f"Proposed energy scope: {proposed_measurements['energy_scope'] or 'Not recorded'}",
		f"Baseline carbon factor: {_number_text(baseline_measurements['carbon_intensity'], baseline_measurements['carbon_intensity_unit'] or '')}; source: {baseline_measurements['carbon_intensity_source'] or 'Not recorded'}; region: {baseline_measurements['carbon_intensity_region'] or 'Not recorded'}",
		f"Proposed carbon factor: {_number_text(proposed_measurements['carbon_intensity'], proposed_measurements['carbon_intensity_unit'] or '')}; source: {proposed_measurements['carbon_intensity_source'] or 'Not recorded'}; region: {proposed_measurements['carbon_intensity_region'] or 'Not recorded'}",
	]
	for condition_name, condition in (
		("Baseline", baseline),
		("Proposed", proposed),
	):
		if condition["reason"]:
			lines.append(
				f"{condition_name} recorded condition reason: {condition['reason']}"
			)
		measurements = condition["measurements"]
		if measurements["energy_value"] is None and measurements["energy_reason"]:
			lines.append(
				f"{condition_name} recorded energy unavailability reason: "
				f"{measurements['energy_reason']}"
			)
		if measurements["carbon_value"] is None and measurements["carbon_reason"]:
			lines.append(
				f"{condition_name} recorded carbon unavailability reason: "
				f"{measurements['carbon_reason']}"
			)
	for issue in issues:
		lines.append(f"Artifact warning: {issue}")
	lines.extend(
		[
			"",
			"============================================================",
			"END OF REPORT",
			"============================================================",
			"",
		]
	)
	return "\n".join(lines)


def generate_report(study_dir: Path) -> Path:
	study_dir = study_dir.resolve()
	if not study_dir.is_dir():
		raise NotADirectoryError(f"Study folder does not exist: {study_dir}")
	report_path = study_dir / f"{study_dir.name}.txt"
	report_text = render_report(study_dir)
	temporary_path: Path | None = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w",
			encoding="utf-8",
			newline="\n",
			dir=study_dir,
			prefix=f".{study_dir.name}.",
			suffix=".tmp",
			delete=False,
		) as temporary:
			temporary.write(report_text)
			temporary_path = Path(temporary.name)
		os.replace(temporary_path, report_path)
	finally:
		if temporary_path is not None and temporary_path.exists():
			temporary_path.unlink()
	return report_path


def discover_studies(root: Path) -> list[Path]:
	if not root.is_dir():
		raise NotADirectoryError(f"Research runs folder does not exist: {root}")
	return sorted(
		(
			path
			for path in root.iterdir()
			if path.is_dir()
			and any(
				(path / filename).is_file()
				for filename in (
					"experiment_manifest.json",
					"attempts.json",
					"config.json",
				)
			)
		),
		key=lambda path: path.name.casefold(),
	)


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(
		description="Generate one named text report per saved experiment study."
	)
	parser.add_argument(
		"--root",
		type=Path,
		default=Path(__file__).resolve().parents[1] / "research_runs",
		help="Research runs directory used with --all (default: project research_runs)",
	)
	parser.add_argument(
		"--study",
		type=Path,
		help="Generate a report for one study folder",
	)
	parser.add_argument(
		"--all",
		action="store_true",
		help="Generate reports for every discovered study under --root",
	)
	args = parser.parse_args(argv)
	if args.study is not None and args.all:
		parser.error("--study and --all cannot be used together")
	if args.study is None and not args.all:
		parser.error("specify --study <folder> or --all")

	if args.study is not None:
		study_dirs = [args.study]
	else:
		try:
			study_dirs = discover_studies(args.root.resolve())
		except (OSError, NotADirectoryError) as error:
			print(f"report generation failed: {error}", file=sys.stderr)
			return 1

	failed = 0
	for study_dir in study_dirs:
		try:
			report_path = generate_report(study_dir)
		except (OSError, ValueError) as error:
			failed += 1
			print(
				f"report generation failed for {study_dir}: {error}",
				file=sys.stderr,
			)
			continue
		print(f"Generated: {report_path}")
	print(
		f"Reports generated: {len(study_dirs) - failed}; "
		f"failed: {failed}; discovered: {len(study_dirs)}"
	)
	return 1 if failed else 0


if __name__ == "__main__":
	raise SystemExit(main())
