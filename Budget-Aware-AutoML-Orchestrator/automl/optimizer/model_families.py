"""Estimator-family mapping and model construction."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.preprocessing import LabelEncoder

FLAML_ESTIMATOR_FAMILIES = {
	"lgbm": "lightgbm",
	"rf": "random_forest",
	"xgboost": "xgboost",
	"extra_tree": "extra_trees",
	"xgb_limitdepth": "xgboost_limitdepth",
	"sgd": "sgd",
	"catboost": "catboost",
	"lrl1": "logistic_l1",
}
CLASSIFICATION_ONLY_FAMILIES = frozenset({"logistic_l1"})
EARLY_STOPPING_ROUNDS = 20
SGD_VALIDATION_FRACTION = 0.1
SGD_N_ITER_NO_CHANGE = 5


def estimator_early_stopping_parameters(estimator: Any) -> dict[str, Any]:
	"""Return effective early-stopping-related constructor parameters."""
	get_params = getattr(estimator, "get_params", None)
	if not callable(get_params):
		return {}
	parameters = get_params(deep=False)
	return {
		name: parameters[name]
		for name in (
			"early_stopping",
			"early_stopping_rounds",
			"n_iter_no_change",
			"validation_fraction",
		)
		if name in parameters
	}


def candidate_early_stopping_fit_configuration(
	family: str,
	estimator: Any,
) -> dict[str, Any]:
	"""Describe effective early-stopping settings used by the candidate fit."""
	parameters = estimator_early_stopping_parameters(estimator)
	if family == "lightgbm":
		return {
			"enabled": True,
			"method": "lightgbm_callback",
			"stopping_rounds": EARLY_STOPPING_ROUNDS,
			"verbose": False,
			"validation_data": "x_validation",
		}
	if family == "catboost":
		stopping_rounds = parameters.get("early_stopping_rounds")
		return {
			"enabled": stopping_rounds is not None,
			"method": "catboost_fit_parameter",
			"stopping_rounds": stopping_rounds,
			"verbose": False,
			"validation_data": "x_validation",
		}
	if family in {"xgboost", "xgboost_limitdepth"}:
		stopping_rounds = parameters.get("early_stopping_rounds")
		return {
			"enabled": stopping_rounds is not None,
			"method": "estimator_parameter",
			"stopping_rounds": stopping_rounds,
			"verbose": False,
			"validation_data": "x_validation",
		}
	if parameters.get("early_stopping"):
		return {
			"enabled": True,
			"method": "estimator_internal_validation",
			"n_iter_no_change": parameters.get("n_iter_no_change"),
			"validation_fraction": parameters.get("validation_fraction"),
		}
	return {"enabled": False}


class _LabelEncodedClassifier(ClassifierMixin, BaseEstimator):
	"""Adapt XGBoost's encoded class requirements to the original target labels."""

	def __init__(self, estimator: Any) -> None:
		self.estimator = estimator

	def fit(self, features: Any, target: Any) -> _LabelEncodedClassifier:
		self.label_encoder_ = LabelEncoder().fit(target)
		self.estimator_ = clone(self.estimator)
		self.estimator_.fit(features, self.label_encoder_.transform(target))
		self.classes_ = self.label_encoder_.classes_
		return self

	def predict(self, features: Any) -> np.ndarray:
		encoded_predictions = self.estimator_.predict(features).astype(int)
		return self.label_encoder_.inverse_transform(encoded_predictions)

	def predict_proba(self, features: Any) -> np.ndarray:
		return self.estimator_.predict_proba(features)


def model_family(best_estimator: str, model: Any | None = None) -> str | None:
	"""Map an exact FLAML estimator name or wrapped estimator type to a family."""
	estimator_name = str(best_estimator).strip().lower()
	if estimator_name in FLAML_ESTIMATOR_FAMILIES:
		return FLAML_ESTIMATOR_FAMILIES[estimator_name]

	identifiers = [estimator_name]
	current = model
	visited: set[int] = set()
	while current is not None and id(current) not in visited:
		visited.add(id(current))
		estimator_type = type(current)
		identifiers.extend(
			(
				estimator_type.__name__.lower(),
				estimator_type.__module__.lower(),
			)
		)
		current = next(
			(
				getattr(current, attribute, None)
				for attribute in ("estimator", "model")
				if getattr(current, attribute, None) is not current
			),
			None,
		)

	combined = " ".join(identifiers)
	if "catboost" in combined:
		return "catboost"
	if "lightgbm" in combined or "lgbm" in combined:
		return "lightgbm"
	if "xgb_limitdepth" in combined or "xgboostlimitdepth" in combined:
		return "xgboost_limitdepth"
	if "xgboost" in combined or "xgbclassifier" in combined or "xgbregressor" in combined:
		return "xgboost"
	if "extratrees" in combined or "extra_tree" in combined:
		return "extra_trees"
	if "randomforest" in combined or "random_forest" in combined:
		return "random_forest"
	if "sgdclassifier" in combined or "sgdregressor" in combined:
		return "sgd"
	if "lrl1" in combined:
		return "logistic_l1"
	return None


def normalize_flaml_parameters(
	family: str,
	parameters: dict[str, Any],
	task_type: str,
) -> dict[str, Any]:
	"""Convert FLAML configuration parameters to final estimator constructor parameters."""
	normalized = dict(parameters)
	normalized.pop("FLAML_sample_size", None)
	if family in {"random_forest", "extra_trees"}:
		if "max_leaves" in normalized:
			max_leaves = normalized.pop("max_leaves")
			normalized.setdefault("max_leaf_nodes", max_leaves)
		if task_type == "regression":
			normalized.pop("criterion", None)
	elif family == "lightgbm" and "log_max_bin" in normalized:
		log_max_bin = normalized.pop("log_max_bin")
		normalized.setdefault("max_bin", (1 << log_max_bin) - 1)
	return normalized


def _create_estimator(
	family: str,
	task_type: str,
	parameters: dict[str, Any],
	random_seed: int,
	early_stopping: bool,
) -> Any:
	if task_type not in {"classification", "regression"}:
		raise ValueError(f"Unsupported task type: {task_type}")
	if family in CLASSIFICATION_ONLY_FAMILIES and task_type != "classification":
		raise ValueError(f"The {family} estimator only supports classification.")

	if family == "lightgbm":
		from lightgbm import LGBMClassifier, LGBMRegressor

		estimator_type = LGBMClassifier if task_type == "classification" else LGBMRegressor
		return estimator_type(
			**parameters,
			n_jobs=1,
			random_state=random_seed,
			verbosity=-1,
			subsample_freq=1,
		)
	if family in {"xgboost", "xgboost_limitdepth"}:
		from xgboost import XGBClassifier, XGBRegressor

		estimator_type = XGBClassifier if task_type == "classification" else XGBRegressor
		options: dict[str, Any] = {
			**parameters,
			"n_jobs": 1,
			"random_state": random_seed,
			"verbosity": 0,
		}
		if early_stopping:
			options["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
		return estimator_type(**options)
	if family == "catboost":
		from catboost import CatBoostClassifier, CatBoostRegressor

		estimator_type = CatBoostClassifier if task_type == "classification" else CatBoostRegressor
		return estimator_type(
			**parameters,
			thread_count=1,
			random_seed=random_seed,
			verbose=False,
			allow_writing_files=False,
			**(
				{"early_stopping_rounds": EARLY_STOPPING_ROUNDS}
				if early_stopping
				else {}
			),
		)
	if family in {"random_forest", "extra_trees"}:
		from sklearn.ensemble import (
			ExtraTreesClassifier,
			ExtraTreesRegressor,
			RandomForestClassifier,
			RandomForestRegressor,
		)

		if family == "random_forest":
			estimator_type = (
				RandomForestClassifier
				if task_type == "classification"
				else RandomForestRegressor
			)
		else:
			estimator_type = (
				ExtraTreesClassifier
				if task_type == "classification"
				else ExtraTreesRegressor
			)
		return estimator_type(
			**parameters,
			n_jobs=1,
			random_state=random_seed,
		)
	if family == "sgd":
		from sklearn.linear_model import SGDClassifier, SGDRegressor

		estimator_type = SGDClassifier if task_type == "classification" else SGDRegressor
		return estimator_type(
			**parameters,
			random_state=random_seed,
			early_stopping=early_stopping,
			validation_fraction=SGD_VALIDATION_FRACTION,
			n_iter_no_change=SGD_N_ITER_NO_CHANGE,
		)
	if family == "logistic_l1":
		from sklearn.linear_model import LogisticRegression

		return LogisticRegression(
			**parameters,
			solver="saga",
			penalty="l1",
			random_state=random_seed,
		)
	raise ValueError(f"Unsupported Optuna model family: {family}")
