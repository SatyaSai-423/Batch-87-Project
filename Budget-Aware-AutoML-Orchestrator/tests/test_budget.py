"""Tests for budget-aware logic."""

import pandas as pd
import pytest

from automl.trainer import AutoMLTrainer


def _create_trainer(**kwargs) -> AutoMLTrainer:
	"""Create a trainer without running the FLAML workflow."""
	data = pd.DataFrame({"feature": [1, 2, 3, 4], "target": [0, 1, 0, 1]})
	return AutoMLTrainer(data, target_column="target", **kwargs)


def test_default_time_budget_is_30_seconds() -> None:
	"""The default training budget is 30 seconds."""
	trainer = _create_trainer()

	assert trainer.time_budget == 30


def test_custom_time_budget_is_accepted() -> None:
	"""A positive custom training budget is stored on the trainer."""
	trainer = _create_trainer(time_budget=10)

	assert trainer.time_budget == 10


@pytest.mark.parametrize("time_budget", [0, -1])
def test_non_positive_time_budget_raises_value_error(time_budget: int) -> None:
	"""Zero and negative budgets are rejected."""
	with pytest.raises(ValueError, match="time_budget must be greater than zero"):
		_create_trainer(time_budget=time_budget)


@pytest.mark.parametrize("time_budget", [1, 30, 60])
def test_boundary_budget_values_are_accepted(time_budget: int) -> None:
	"""Minimal and common budget values remain valid and preserved."""
	trainer = _create_trainer(time_budget=time_budget)

	assert trainer.time_budget == time_budget


def test_large_budget_is_accepted() -> None:
	"""Large positive budgets are stored without modification."""
	trainer = _create_trainer(time_budget=600)

	assert trainer.time_budget == 600


def test_string_budget_values_are_invalid() -> None:
	"""Non-numeric budget types are rejected by Python comparisons."""
	with pytest.raises(TypeError):
		_create_trainer(time_budget="10")
