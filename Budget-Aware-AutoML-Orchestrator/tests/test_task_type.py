"""Tests for authoritative task-type resolution and target validation."""

import pandas as pd
import pytest

from automl.task_type import resolve_task_type


def test_auto_resolves_classification_and_regression() -> None:
	assert resolve_task_type(pd.Series(["a", "b", "a"])) == "classification"
	assert resolve_task_type(pd.Series([0.1, 0.2, 0.3])) == "regression"


def test_explicit_classification_overrides_high_cardinality_numeric_heuristic() -> None:
	target = pd.Series(range(30))

	assert resolve_task_type(target) == "regression"
	assert resolve_task_type(target, "classification") == "classification"


def test_explicit_regression_accepts_numeric_class_labels() -> None:
	assert resolve_task_type(pd.Series([0, 1, 0, 1]), "regression") == "regression"


@pytest.mark.parametrize(
	("target", "task_type", "message"),
	[
		(pd.Series([0.1, 0.2, 0.3]), "classification", "binary or multiclass"),
		(pd.Series(["1", "2", "3"]), "regression", "numeric target"),
		(pd.Series([True, False, True]), "regression", "numeric target"),
	],
)
def test_explicit_task_rejects_incompatible_targets(
	target: pd.Series,
	task_type: str,
	message: str,
) -> None:
	with pytest.raises(ValueError, match=message):
		resolve_task_type(target, task_type)


def test_invalid_requested_task_type_is_rejected() -> None:
	with pytest.raises(ValueError, match="task_type must be one of"):
		resolve_task_type(pd.Series([0, 1]), "clustering")


@pytest.mark.parametrize("target", [pd.Series([1.0, float("inf")]), pd.Series([1.0, float("nan")])])
def test_regression_rejects_non_finite_targets(target: pd.Series) -> None:
	with pytest.raises(ValueError):
		resolve_task_type(target, "regression")
