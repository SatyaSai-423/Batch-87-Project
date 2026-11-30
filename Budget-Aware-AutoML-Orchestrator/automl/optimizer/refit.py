"""Final estimator construction and training."""

from __future__ import annotations

import time
from typing import Any

from sklearn.preprocessing import LabelEncoder

from .model_families import (
	_LabelEncodedClassifier,
	_create_estimator,
	model_family,
)


def _empty_result(
	status: str,
	started_at: float,
	family: str | None = None,
) -> dict[str, Any]:
	return {
		"optuna_status": status,
		"optuna_model_family": family,
		"optuna_model_name": None,
		"optuna_best_score": None,
		"optuna_best_params": {},
		"optuna_n_trials": 0,
		"optuna_trial_limit": 0,
		"optuna_completed_trials": 0,
		"optuna_pruned_trials": 0,
		"optuna_failed_trials": 0,
		"optuna_time": float(time.monotonic() - started_at),
		"optuna_best_trial": None,
		"optuna_trials": [],
		"optuna_stop_reason": status,
	}


def fit_final_model(
	*,
	best_estimator: str,
	task_type: str,
	parameters: dict[str, Any],
	x_train: Any,
	y_train: Any,
	deadline: float | None = None,
	random_seed: int = 42,
) -> Any:
	"""Fit the tuned estimator on already-preprocessed training features."""
	family = model_family(best_estimator)
	if family is None:
		raise ValueError(f"Unsupported Optuna model family: {best_estimator}")
	estimator = _create_estimator(
		family,
		task_type,
		parameters,
		random_seed,
		early_stopping=False,
	)
	if family in {"xgboost", "xgboost_limitdepth"} and task_type == "classification":
		estimator = _LabelEncodedClassifier(estimator)
	if deadline is not None and time.monotonic() >= deadline:
		raise TimeoutError("Training deadline reached before the final model fit.")
	estimator.fit(x_train, y_train)
	return estimator
