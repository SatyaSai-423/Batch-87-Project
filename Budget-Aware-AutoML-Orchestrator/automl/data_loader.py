"""Utilities for validating and loading tabular datasets."""

from pathlib import Path
from typing import TypedDict

import pandas as pd


class DatasetSummary(TypedDict):
	"""Summary information for a loaded dataset."""

	rows: int
	columns: int
	missing_values: int
	column_names: list[str]
	data_types: dict[str, str]


class DataLoader:
	"""Validate, load, and summarize a CSV dataset."""

	def __init__(self, file_path: str | Path) -> None:
		"""Create a loader for an existing CSV file."""
		self.file_path = Path(file_path)
		self._validate_file()
		self._data: pd.DataFrame | None = None

	def _validate_file(self) -> None:
		"""Validate that the configured path points to a CSV file."""
		if not self.file_path.exists():
			raise FileNotFoundError(f"Dataset file not found: {self.file_path}")
		if not self.file_path.is_file():
			raise ValueError(f"Dataset path is not a file: {self.file_path}")
		if self.file_path.suffix.lower() != ".csv":
			raise ValueError("Only .csv files are supported")

	def load_data(self) -> pd.DataFrame:
		"""Load the CSV file and return it as a pandas DataFrame."""
		try:
			data = pd.read_csv(self.file_path)
		except pd.errors.EmptyDataError as error:
			raise ValueError("The dataset is empty") from error

		if data.empty:
			raise ValueError("The dataset is empty")

		self._data = data
		return data

	def dataset_summary(self) -> DatasetSummary:
		"""Return dimensions, missing values, columns, and data types."""
		data = self._data if self._data is not None else self.load_data()
		return {
			"rows": len(data),
			"columns": len(data.columns),
			"missing_values": int(data.isna().sum().sum()),
			"column_names": data.columns.tolist(),
			"data_types": {column: str(dtype) for column, dtype in data.dtypes.items()},
		}
