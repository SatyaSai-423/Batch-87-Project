"""Family-specific Optuna parameter search spaces."""

from __future__ import annotations

from typing import Any

import optuna


def _suggest_parameters(
	trial: optuna.Trial,
	family: str,
	task_type: str,
) -> dict[str, Any]:
	if family == "lightgbm":
		return {
			"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
			"num_leaves": trial.suggest_int("num_leaves", 8, 64),
			"max_depth": trial.suggest_int("max_depth", 3, 12),
			"min_child_samples": trial.suggest_int("min_child_samples", 5, 30),
			"subsample": trial.suggest_float("subsample", 0.6, 1.0),
			"colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
			"reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
			"reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
			"n_estimators": trial.suggest_int("n_estimators", 50, 250),
		}
	if family in {"xgboost", "xgboost_limitdepth"}:
		parameters = {
			"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
			"max_depth": trial.suggest_int(
				"max_depth",
				2 if family == "xgboost" else 1,
				10 if family == "xgboost" else 8,
			),
			"min_child_weight": trial.suggest_float(
				"min_child_weight", 0.1, 10.0, log=True
			),
			"subsample": trial.suggest_float("subsample", 0.6, 1.0),
			"colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
			"reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
			"reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
			"n_estimators": trial.suggest_int("n_estimators", 50, 250),
		}
		if family == "xgboost_limitdepth":
			parameters["grow_policy"] = "depthwise"
		return parameters
	if family == "catboost":
		return {
			"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
			"depth": trial.suggest_int("depth", 3, 8),
			"l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-3, 10.0, log=True),
			"random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
			"bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 2.0),
			"iterations": trial.suggest_int("iterations", 50, 250),
		}
	if family in {"random_forest", "extra_trees"}:
		return {
			"n_estimators": trial.suggest_int("n_estimators", 50, 250),
			"max_depth": trial.suggest_categorical(
				"max_depth", [None, 4, 8, 16, 24]
			),
			"min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
			"min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
			"max_features": trial.suggest_float("max_features", 0.5, 1.0),
			"criterion": (
				trial.suggest_categorical(
					"criterion", ["gini", "entropy", "log_loss"]
				)
				if task_type == "classification"
				else trial.suggest_categorical(
					"criterion", ["squared_error", "absolute_error"]
				)
			),
		}
	if family == "sgd":
		is_classification = task_type == "classification"
		losses = (
			["hinge", "log_loss", "modified_huber"]
			if is_classification
			else [
				"squared_error",
				"huber",
				"epsilon_insensitive",
				"squared_epsilon_insensitive",
			]
		)
		learning_rate = trial.suggest_categorical(
			"learning_rate", ["optimal", "invscaling", "adaptive"]
		)
		penalty = trial.suggest_categorical("penalty", ["l1", "l2", "elasticnet", None])
		parameters = {
			"loss": trial.suggest_categorical("loss", losses),
			"penalty": penalty,
			"alpha": trial.suggest_float("alpha", 1e-6, 0.1, log=True),
			"learning_rate": learning_rate,
			"max_iter": trial.suggest_int("max_iter", 500, 2000),
			"tol": trial.suggest_float("tol", 1e-4, 1e-2, log=True),
			"average": trial.suggest_categorical("average", [False, True]),
		}
		if penalty == "elasticnet":
			parameters["l1_ratio"] = trial.suggest_float("l1_ratio", 0.05, 0.95)
		if learning_rate != "optimal":
			parameters["eta0"] = trial.suggest_float("eta0", 1e-4, 0.1, log=True)
		if learning_rate == "invscaling":
			parameters["power_t"] = trial.suggest_float("power_t", 0.1, 0.9)
		if (is_classification and parameters["loss"] == "modified_huber") or (
			not is_classification
			and parameters["loss"] in {"huber", "epsilon_insensitive", "squared_epsilon_insensitive"}
		):
			parameters["epsilon"] = trial.suggest_float("epsilon", 1e-3, 0.5, log=True)
		return parameters
	if family == "logistic_l1":
		if task_type != "classification":
			raise ValueError("FLAML's lrl1 estimator only supports classification.")
		return {
			"C": trial.suggest_float("C", 1e-3, 100.0, log=True),
			"max_iter": trial.suggest_int("max_iter", 500, 2000),
			"tol": trial.suggest_float("tol", 1e-4, 1e-2, log=True),
		}
	raise ValueError(f"Unsupported Optuna model family: {family}")
