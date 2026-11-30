"""Optuna configuration parsing."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OptunaConfig:
	"""Optuna settings loaded from the application's environment."""

	enabled: bool = True
	n_trials: int = 20
	min_remaining_seconds: float = 2.0

	@classmethod
	def from_environment(
		cls,
		*,
		enabled: bool | None = None,
	) -> OptunaConfig:
		"""Read tuning limits and optionally override the legacy environment mode."""
		if enabled is None:
			enabled_value = os.getenv("OPTUNA_ENABLED", "true").strip().lower()
			if enabled_value not in {"true", "false", "1", "0", "yes", "no"}:
				raise ValueError("OPTUNA_ENABLED must be a boolean value.")
			optuna_enabled = enabled_value in {"true", "1", "yes"}
		elif isinstance(enabled, bool):
			optuna_enabled = enabled
		else:
			raise TypeError("enabled must be a boolean when provided")

		try:
			n_trials = int(os.getenv("OPTUNA_N_TRIALS", "20"))
			min_remaining_seconds = float(
				os.getenv("OPTUNA_MIN_REMAINING_SECONDS", "2")
			)
		except ValueError as error:
			raise ValueError(
				"OPTUNA_N_TRIALS must be an integer and "
				"OPTUNA_MIN_REMAINING_SECONDS must be numeric."
			) from error

		if n_trials < 1:
			raise ValueError("OPTUNA_N_TRIALS must be greater than zero.")
		if not np.isfinite(min_remaining_seconds) or min_remaining_seconds < 0:
			raise ValueError(
				"OPTUNA_MIN_REMAINING_SECONDS must be a finite non-negative number."
			)

		return cls(
			enabled=optuna_enabled,
			n_trials=n_trials,
			min_remaining_seconds=min_remaining_seconds,
		)
