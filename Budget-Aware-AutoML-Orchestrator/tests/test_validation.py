"""Tests for validation checks."""

import pandas as pd
import pytest

from automl.trainer import AutoMLTrainer


def test_invalid_target_column_raises_value_error() -> None:
	"""A target column not present in the data is rejected."""
	data = pd.DataFrame({"feature": [1, 2], "target": [0, 1]})

	with pytest.raises(ValueError, match="Target column not found"):
		AutoMLTrainer(data, target_column="missing")


def test_empty_dataframe_raises_value_error() -> None:
	"""An empty DataFrame is rejected."""
	data = pd.DataFrame({"feature": [], "target": []})

	with pytest.raises(ValueError, match="training dataset cannot be empty"):
		AutoMLTrainer(data, target_column="target")


def test_duplicate_target_names_are_rejected() -> None:
	"""Duplicate target column names create an invalid training schema."""
	data = pd.DataFrame([[1, 0, 0], [2, 1, 1]], columns=["feature", "target", "target"])

	with pytest.raises((ValueError, TypeError)):
		AutoMLTrainer(data, target_column="target")
