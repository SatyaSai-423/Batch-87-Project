"""Import existing CSV experiment history into the configured database."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from automl.database import initialize_database, save_experiment
from automl.logger import ExperimentLogger


def migrate_history(csv_path: str | Path | None = None) -> tuple[int, int]:
	"""Import CSV rows idempotently without modifying the source file.

	Legacy records without a recorded search duration retain it as NULL; no
	performance or resource measurements are inferred during migration.
	"""
	source = Path(csv_path) if csv_path is not None else ExperimentLogger.DEFAULT_LOG_PATH
	if not source.is_file():
		raise FileNotFoundError(f"Experiment history CSV not found: {source}")

	initialize_database()
	data = pd.read_csv(source)
	imported = 0
	skipped = 0
	for row in data.to_dict(orient="records"):
		record = {key: _clean_value(value) for key, value in row.items()}
		record.setdefault("best_model", record.get("best_model_name"))
		record.setdefault("cpu", record.get("cpu_usage"))
		record.setdefault("ram", record.get("ram_usage"))
		if save_experiment(record):
			imported += 1
		else:
			skipped += 1
	return imported, skipped


def _clean_value(value: Any) -> Any:
	if pd.isna(value):
		return None
	return value


def main() -> None:
	parser = argparse.ArgumentParser(description="Import CSV experiment history into MySQL.")
	parser.add_argument(
		"--csv",
		type=Path,
		default=ExperimentLogger.DEFAULT_LOG_PATH,
		help="Path to the existing experiment history CSV.",
	)
	args = parser.parse_args()
	imported, skipped = migrate_history(args.csv)
	print(f"Imported {imported} experiment(s); skipped {skipped} duplicate(s).")


if __name__ == "__main__":
	main()
