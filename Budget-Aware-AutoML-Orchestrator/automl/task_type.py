"""Authoritative target validation and task-type resolution."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.utils.multiclass import type_of_target


TaskType = Literal["auto", "classification", "regression"]
ResolvedTaskType = Literal["classification", "regression"]


def resolve_task_type(
	target: pd.Series,
	requested_task_type: TaskType | str = "auto",
) -> ResolvedTaskType:
	"""Resolve a requested task and validate that the target supports it."""
	if requested_task_type not in {"auto", "classification", "regression"}:
		raise ValueError(
			"task_type must be one of: auto, classification, regression"
		)
	if not isinstance(target, pd.Series):
		raise TypeError("The target must be a one-dimensional pandas Series")
	if target.empty:
		raise ValueError("The target column cannot be empty")
	if target.isna().any():
		raise ValueError("The target column cannot contain missing values")
	if (
		pd.api.types.is_numeric_dtype(target)
		and not pd.api.types.is_bool_dtype(target)
		and not pd.api.types.is_complex_dtype(target)
	):
		_validate_finite_values(target)

	try:
		target_kind = type_of_target(target)
	except (TypeError, ValueError) as error:
		raise ValueError("Unsupported target type") from error

	if requested_task_type == "classification":
		if target_kind not in {"binary", "multiclass"}:
			raise ValueError(
				"Classification requires a binary or multiclass target."
			)
		return "classification"

	if requested_task_type == "regression":
		_validate_regression_target(target)
		return "regression"

	if target_kind in {"continuous", "continuous-multioutput"}:
		_validate_regression_target(target)
		return "regression"
	if target_kind in {"binary", "multiclass", "multilabel-indicator"}:
		if pd.api.types.is_numeric_dtype(target) and target.nunique() > 20:
			_validate_regression_target(target)
			return "regression"
		return "classification"
	raise ValueError(f"Unsupported target type: {target_kind}")


def _validate_regression_target(target: pd.Series) -> None:
	if (
		not pd.api.types.is_numeric_dtype(target)
		or pd.api.types.is_bool_dtype(target)
		or pd.api.types.is_complex_dtype(target)
	):
		raise ValueError("Regression requires a numeric target column.")
	_validate_finite_values(target)


def _validate_finite_values(target: pd.Series) -> None:
	try:
		values = target.to_numpy(dtype=float)
	except (TypeError, ValueError, OverflowError) as error:
		raise ValueError("Target values must be finite and numeric.") from error
	if not np.isfinite(values).all():
		raise ValueError("Target values must be finite.")
