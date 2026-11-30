"""Tests for data loading behavior."""

import pandas as pd
import pytest

from automl.data_loader import DataLoader


def test_loads_valid_csv(tmp_path):
	"""A valid CSV is loaded as a DataFrame."""
	dataset_path = tmp_path / "dataset.csv"
	dataset_path.write_text("name,value\nalpha,1\nbeta,2\n", encoding="utf-8")

	data = DataLoader(dataset_path).load_data()

	assert isinstance(data, pd.DataFrame)
	assert data.shape == (2, 2)


def test_missing_file_raises_file_not_found_error(tmp_path):
	"""A missing dataset path raises FileNotFoundError."""
	with pytest.raises(FileNotFoundError):
		DataLoader(tmp_path / "missing.csv")


def test_invalid_extension_raises_value_error(tmp_path):
	"""Non-CSV files are rejected."""
	dataset_path = tmp_path / "dataset.txt"
	dataset_path.write_text("value\n1\n", encoding="utf-8")

	with pytest.raises(ValueError, match="Only .csv files are supported"):
		DataLoader(dataset_path)


def test_empty_dataset_raises_value_error(tmp_path):
	"""An empty CSV raises ValueError when loaded."""
	dataset_path = tmp_path / "empty.csv"
	dataset_path.write_text("", encoding="utf-8")

	with pytest.raises(ValueError, match="dataset is empty"):
		DataLoader(dataset_path).load_data()


def test_malformed_csv_raises_unicode_error(tmp_path):
	"""Files with invalid text encoding are rejected during load."""
	dataset_path = tmp_path / "bad.csv"
	dataset_path.write_bytes(b"name,value\nalpha,\xff\n")

	with pytest.raises(UnicodeDecodeError):
		DataLoader(dataset_path).load_data()


def test_load_data_preserves_column_names_and_order(tmp_path):
	"""CSV column names and ordering are preserved exactly as read."""
	dataset_path = tmp_path / "dataset.csv"
	dataset_path.write_text("name,score,category\nalpha,10,red\nbeta,20,blue\n", encoding="utf-8")

	data = DataLoader(dataset_path).load_data()

	assert list(data.columns) == ["name", "score", "category"]
	assert data["name"].tolist() == ["alpha", "beta"]
