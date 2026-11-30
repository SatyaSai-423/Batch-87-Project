"""Tests for metric computation."""

import pytest

from automl.metrics import calculate_metric


def test_accuracy_is_calculated_for_classification() -> None:
	"""Classification metrics use accuracy."""
	assert calculate_metric([0, 1, 1, 0], [0, 1, 0, 0], "classification") == 0.75


def test_r2_is_calculated_for_regression() -> None:
	"""Regression metrics use R²."""
	assert calculate_metric([1, 2, 3, 4], [1, 2, 3, 3], "regression") == pytest.approx(0.8)


def test_invalid_task_type_raises_value_error() -> None:
	"""Unsupported task types are rejected."""
	with pytest.raises(ValueError, match="Unsupported task type"):
		calculate_metric([1, 2], [1, 2], "clustering")


def test_accuracy_is_one_for_perfect_predictions() -> None:
	"""Perfect classification predictions return an accuracy score of 1.0."""
	assert calculate_metric([1, 0, 1, 0], [1, 0, 1, 0], "classification") == pytest.approx(1.0)


def test_accuracy_is_zero_for_all_wrong_predictions() -> None:
	"""Every incorrect prediction produces zero accuracy."""
	assert calculate_metric([1, 0, 1, 0], [0, 1, 0, 1], "classification") == pytest.approx(0.0)


def test_r2_is_one_for_perfect_regression_fit() -> None:
	"""A perfect regression prediction yields an R² score of 1.0."""
	assert calculate_metric([1, 2, 3, 4], [1, 2, 3, 4], "regression") == pytest.approx(1.0)


def test_r2_can_be_negative_for_bad_regression_predictions() -> None:
	"""Poor regression predictions can fall below zero."""
	assert calculate_metric([1, 2, 3], [3, 3, 3], "regression") < 0.0


def test_invalid_input_lengths_raise_value_error() -> None:
	"""Mismatched prediction lengths are rejected by sklearn."""
	with pytest.raises(ValueError):
		calculate_metric([1, 2, 3], [1, 2], "classification")
