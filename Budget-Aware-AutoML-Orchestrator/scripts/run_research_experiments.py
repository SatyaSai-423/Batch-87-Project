"""Run an explicitly configured batch of baseline/contribution conditions."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from automl.research.runner import (
	ExperimentAttempt,
	ExperimentCondition,
	ResearchDataset,
	expand_conditions,
	run_conditions,
	validate_output_directory,
)
from automl.data_loader import DataLoader


@dataclass(frozen=True)
class ResearchBatchConfiguration:
	"""Validated configuration consumed by the research batch CLI."""

	study_id: str
	output_dir: Path
	conditions: tuple[ExperimentCondition, ...]
	repetitions: int


def _require_string(value: Any, name: str) -> str:
	if not isinstance(value, str) or not value.strip():
		raise ValueError(f"{name} must be a non-empty string")
	return value


def _require_list(value: Any, name: str) -> list[Any]:
	if not isinstance(value, list) or not value:
		raise ValueError(f"{name} must be a non-empty JSON array")
	return value


def load_experiment_config(config_path: str | Path) -> ResearchBatchConfiguration:
	"""Read and validate a JSON batch config without starting training."""
	path = Path(config_path)
	try:
		document = json.loads(path.read_text(encoding="utf-8"))
	except json.JSONDecodeError as error:
		raise ValueError(f"Invalid JSON configuration: {error}") from error
	if not isinstance(document, dict):
		raise ValueError("Configuration root must be a JSON object")
	expected_keys = {
		"study_id",
		"output_dir",
		"datasets",
		"modes",
		"seeds",
		"requested_budgets",
		"repetitions",
	}
	unknown = set(document) - expected_keys
	missing = expected_keys - set(document)
	if missing:
		raise ValueError(f"Missing configuration fields: {sorted(missing)}")
	if unknown:
		raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")

	study_id = _require_string(document["study_id"], "study_id")
	output_value = _require_string(document["output_dir"], "output_dir")
	output_dir = Path(output_value)
	if not output_dir.is_absolute():
		output_dir = path.resolve().parent / output_dir

	datasets: list[ResearchDataset] = []
	for index, item in enumerate(_require_list(document["datasets"], "datasets")):
		if not isinstance(item, dict):
			raise ValueError(f"datasets[{index}] must be a JSON object")
		extra = set(item) - {"path", "target_column", "dataset_name"}
		missing_dataset = {"path", "target_column"} - set(item)
		if missing_dataset or extra:
			raise ValueError(
				f"datasets[{index}] has missing fields {sorted(missing_dataset)} "
				f"or unknown fields {sorted(extra)}"
			)
		dataset_path = Path(_require_string(item["path"], f"datasets[{index}].path"))
		if not dataset_path.is_absolute():
			dataset_path = path.resolve().parent / dataset_path
		target_column = _require_string(
			item["target_column"],
			f"datasets[{index}].target_column",
		)
		dataset_name = item.get("dataset_name")
		if dataset_name is not None:
			dataset_name = _require_string(
				dataset_name,
				f"datasets[{index}].dataset_name",
			)
		datasets.append(
			ResearchDataset(
				dataset_path=dataset_path,
				target_column=target_column,
				dataset_name=dataset_name,
			)
		)
		loaded_data = DataLoader(dataset_path).load_data()
		if target_column not in loaded_data.columns:
			raise ValueError(
				f"Target column not found in dataset: {target_column}"
			)

	modes = _require_list(document["modes"], "modes")
	seeds = _require_list(document["seeds"], "seeds")
	budgets = _require_list(document["requested_budgets"], "requested_budgets")
	repetitions = document["repetitions"]
	if (
		isinstance(repetitions, bool)
		or not isinstance(repetitions, int)
		or repetitions < 1
	):
		raise ValueError("repetitions must be a positive integer")
	replicate_ids = [
		f"replicate-{index:03d}" for index in range(1, repetitions + 1)
	]
	conditions = expand_conditions(
		study_id=study_id,
		datasets=datasets,
		modes=modes,
		seeds=seeds,
		time_budgets=budgets,
		replicate_ids=replicate_ids,
	)
	if output_dir.resolve() in {
		dataset.dataset_path.resolve() for dataset in datasets
	}:
		raise ValueError("output_dir cannot be a dataset file")
	return ResearchBatchConfiguration(
		study_id=study_id,
		output_dir=output_dir,
		conditions=conditions,
		repetitions=repetitions,
	)


def _summary_line(
	study_id: str,
	attempts: tuple[ExperimentAttempt, ...],
	output_dir: Path,
) -> str:
	successes = sum(attempt.status == "success" for attempt in attempts)
	failures = sum(attempt.status == "failure" for attempt in attempts)
	return (
		f"study_id={study_id} attempted={len(attempts)} "
		f"succeeded={successes} failed={failures} output={output_dir}"
	)


def main(argv: list[str] | None = None) -> int:
	parser = argparse.ArgumentParser(
		description="Run a sequential baseline/contribution research batch."
	)
	parser.add_argument("--config", required=True, help="Path to JSON batch configuration")
	parser.add_argument(
		"--resume",
		action="store_true",
		help="Retry failed/interrupted conditions in an existing incomplete study",
	)
	args = parser.parse_args(argv)

	try:
		configuration = load_experiment_config(args.config)
		validate_output_directory(
			configuration.output_dir,
			study_id=configuration.study_id,
			resume=args.resume,
		)
	except (OSError, TypeError, ValueError) as error:
		print(f"configuration error: {error}", file=sys.stderr)
		return 2

	try:
		attempts = run_conditions(
			configuration.conditions,
			output_dir=configuration.output_dir,
			resume=args.resume,
		)
	except Exception as error:
		print(f"research batch failed: {type(error).__name__}: {error}", file=sys.stderr)
		return 1

	print(_summary_line(configuration.study_id, attempts, configuration.output_dir))
	return 1 if any(attempt.status == "failure" for attempt in attempts) else 0


if __name__ == "__main__":
	raise SystemExit(main())
