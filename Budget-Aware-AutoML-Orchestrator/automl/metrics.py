"""Performance metric utilities for the AutoML package."""

from __future__ import annotations

from typing import Sequence

from sklearn.metrics import accuracy_score, r2_score


def calculate_metric(
	y_true: Sequence[float],
	y_pred: Sequence[float],
	task_type: str,
) -> float:
	"""Calculate accuracy or R² for a supported machine-learning task."""
	if task_type == "classification":
		return float(accuracy_score(y_true, y_pred))
	if task_type == "regression":
		return float(r2_score(y_true, y_pred))
	raise ValueError(f"Unsupported task type: {task_type}")
