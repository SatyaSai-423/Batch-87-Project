"""Offline calibration logic for process-attributed CPU energy estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import tempfile
from typing import Any, Sequence

import psutil


SCHEMA_VERSION = 1
ESTIMATOR_VERSION = "cpu-seconds-zero-intercept-v1"
CALIBRATION_SCOPE = "process-attributed CPU energy (calibrated estimate)"
CALIBRATION_METHOD = (
	"Zero-intercept least squares on duration-matched idle-baseline-adjusted "
	"Windows EMI Intel RAPL package-energy observations."
)
ENERGY_NOISE_QUANTILE = 0.95
MIN_VALID_RUNS = 60
REPETITIONS_PER_FAMILY = 10
FIT_FAMILIES = (
	"integer_arithmetic",
	"float_trigonometry",
	"hash_chain",
	"sort_batches",
)
VALIDATION_FAMILIES = ("byte_compression", "matrix_rows")
WORKLOAD_FAMILY_SPLIT = {
	"fit": list(FIT_FAMILIES),
	"validation": list(VALIDATION_FAMILIES),
}

_PICO_WATT_HOURS_PER_WATT_HOUR = 1_000_000_000_000
_MIN_VALIDATION_SAMPLES = 2
_RELATIVE_ERROR_NOISE_FLOOR_MULTIPLIER = 1.0


class CalibrationDataError(ValueError):
	"""Raised when an EMI observation cannot support calibration."""


@dataclass(frozen=True)
class CalibrationObservation:
	"""One controlled workload and its paired EMI idle baseline."""

	run_id: str
	workload_family: str
	repetition: int
	process_cpu_seconds: float | None
	wall_seconds: float | None
	package_energy_wh: float | None
	idle_energy_wh: float | None
	idle_duration_seconds: float | None
	idle_energy_rate_wh_per_second: float | None
	expected_idle_energy_wh: float | None
	adjusted_energy_wh: float | None
	exclusion_reason: str | None = None

	@property
	def is_valid(self) -> bool:
		return self.exclusion_reason is None and self.adjusted_energy_wh is not None


@dataclass(frozen=True)
class CalibrationRecord:
	"""A validated, machine-specific calibration record."""

	schema_version: int
	estimator_version: str
	energy_status: str
	energy_source: str
	calibration_id: str
	calibrated_at: str
	machine_metadata: dict[str, Any]
	calibration_sample_count: int
	workload_family_split: dict[str, list[str]]
	beta_cpu_watts: float
	coefficient_units: str
	cpu_time_range_seconds: list[float]
	fit_sum_cpu_hours_squared: float
	fit_sum_cpu_hours_energy_wh: float
	noise_floor_wh: float
	validation_metrics: dict[str, Any]
	acceptance_result: bool
	calibration_scope: str
	calibration_methodology: str
	raw_study_reference: str

	def to_dict(self) -> dict[str, Any]:
		return asdict(self)


def counter_delta_wh(start_pwh: object, end_pwh: object) -> float:
	"""Validate and convert one cumulative EMI package-counter delta to Wh."""
	if (
		isinstance(start_pwh, bool)
		or not isinstance(start_pwh, int)
		or start_pwh < 0
		or isinstance(end_pwh, bool)
		or not isinstance(end_pwh, int)
		or end_pwh < 0
	):
		raise CalibrationDataError("EMI counter values must be non-negative integers.")
	delta_pwh = end_pwh - start_pwh
	if delta_pwh < 0:
		raise CalibrationDataError("EMI counter decreased; wrap is not assumed.")
	return delta_pwh / _PICO_WATT_HOURS_PER_WATT_HOUR


def adjusted_energy_wh(
	package_energy_wh: object,
	idle_energy_wh: object,
	idle_duration_seconds: object,
	workload_duration_seconds: object,
	noise_floor_wh: object,
) -> float:
	"""Return a valid workload package-energy delta after idle-rate subtraction."""
	values = (
		package_energy_wh,
		idle_energy_wh,
		idle_duration_seconds,
		workload_duration_seconds,
		noise_floor_wh,
	)
	if any(
		isinstance(value, bool)
		or not isinstance(value, (int, float))
		or not math.isfinite(value)
		for value in values
	):
		raise CalibrationDataError("Energy, duration, and noise-floor values must be finite.")
	if package_energy_wh < 0 or idle_energy_wh < 0:
		raise CalibrationDataError("Measured package energy cannot be negative.")
	if idle_duration_seconds <= 0 or workload_duration_seconds <= 0:
		raise CalibrationDataError("Measured interval durations must be positive.")
	if noise_floor_wh < 0:
		raise CalibrationDataError("The empirical noise floor cannot be negative.")

	idle_energy_rate = idle_energy_wh / idle_duration_seconds
	expected_idle_energy = idle_energy_rate * workload_duration_seconds
	adjusted = package_energy_wh - expected_idle_energy
	if not math.isfinite(adjusted):
		raise CalibrationDataError("Baseline-adjusted energy is not finite.")
	if adjusted <= noise_floor_wh:
		raise CalibrationDataError(
			"Baseline-adjusted energy is at or below the empirical measurement/noise floor."
		)
	return float(adjusted)


def make_observation(
	*,
	run_id: str,
	workload_family: str,
	repetition: int,
	process_cpu_seconds: object,
	wall_seconds: object,
	package_energy_wh: object,
	idle_energy_wh: object,
	idle_duration_seconds: object,
	noise_floor_wh: object,
	child_process_detected: bool = False,
	measurement_error: str | None = None,
) -> CalibrationObservation:
	"""Build an observation or retain it with a specific exclusion reason."""
	reason = measurement_error
	if reason is None and child_process_detected:
		reason = "A child process was detected during the workload interval."
	if reason is None:
		for name, value in (
			("process CPU time", process_cpu_seconds),
			("workload wall time", wall_seconds),
			("package energy", package_energy_wh),
			("idle package energy", idle_energy_wh),
			("idle duration", idle_duration_seconds),
		):
			if (
				value is None
				or isinstance(value, bool)
				or not isinstance(value, (int, float))
				or not math.isfinite(value)
			):
				reason = f"{name} is unavailable or invalid."
				break
	if reason is None and (
		process_cpu_seconds < 0
		or wall_seconds <= 0
		or idle_duration_seconds <= 0
	):
		reason = "CPU time or interval duration is invalid."
	if reason is None and process_cpu_seconds <= 0:
		reason = "No positive current-process CPU time was measured."

	adjusted: float | None = None
	idle_rate: float | None = None
	expected_idle: float | None = None
	if reason is None:
		try:
			idle_rate = idle_energy_wh / idle_duration_seconds
			expected_idle = idle_rate * wall_seconds
			adjusted = adjusted_energy_wh(
				package_energy_wh,
				idle_energy_wh,
				idle_duration_seconds,
				wall_seconds,
				noise_floor_wh,
			)
		except CalibrationDataError as error:
			reason = str(error)

	return CalibrationObservation(
		run_id=run_id,
		workload_family=workload_family,
		repetition=repetition,
		process_cpu_seconds=(
			float(process_cpu_seconds)
			if isinstance(process_cpu_seconds, (int, float))
			and not isinstance(process_cpu_seconds, bool)
			and math.isfinite(process_cpu_seconds)
			else None
		),
		wall_seconds=(
			float(wall_seconds)
			if isinstance(wall_seconds, (int, float))
			and not isinstance(wall_seconds, bool)
			and math.isfinite(wall_seconds)
			else None
		),
		package_energy_wh=(
			float(package_energy_wh)
			if isinstance(package_energy_wh, (int, float))
			and not isinstance(package_energy_wh, bool)
			and math.isfinite(package_energy_wh)
			else None
		),
		idle_energy_wh=(
			float(idle_energy_wh)
			if isinstance(idle_energy_wh, (int, float))
			and not isinstance(idle_energy_wh, bool)
			and math.isfinite(idle_energy_wh)
			else None
		),
		idle_duration_seconds=(
			float(idle_duration_seconds)
			if isinstance(idle_duration_seconds, (int, float))
			and not isinstance(idle_duration_seconds, bool)
			and math.isfinite(idle_duration_seconds)
			else None
		),
		idle_energy_rate_wh_per_second=idle_rate,
		expected_idle_energy_wh=expected_idle,
		adjusted_energy_wh=adjusted,
		exclusion_reason=reason,
	)


def empirical_noise_floor_wh(idle_energy_rates_wh_per_second: Sequence[float], duration_seconds: float) -> float:
	"""Estimate a noise floor from paired idle-rate differences at run duration."""
	if (
		isinstance(duration_seconds, bool)
		or not isinstance(duration_seconds, (int, float))
		or not math.isfinite(duration_seconds)
		or duration_seconds <= 0
	):
		raise CalibrationDataError("Noise-floor interval duration must be positive.")
	rates = list(idle_energy_rates_wh_per_second)
	if len(rates) < 20:
		raise CalibrationDataError("At least ten paired idle controls are required.")
	if any(
		isinstance(rate, bool)
		or not isinstance(rate, (int, float))
		or not math.isfinite(rate)
		or rate < 0
		for rate in rates
	):
		raise CalibrationDataError("Idle-control rates must be finite and non-negative.")
	pair_differences = [
		abs(rates[index] - rates[index + 1]) * duration_seconds
		for index in range(0, len(rates) - 1, 2)
	]
	return _quantile(pair_differences, 0.95)


def deterministic_family_split(
	workload_families: Sequence[str],
) -> dict[str, list[str]]:
	"""Return the registered complete-family fit/validation split."""
	families = set(workload_families)
	expected = set(FIT_FAMILIES) | set(VALIDATION_FAMILIES)
	if families != expected:
		raise CalibrationDataError(
			"Workload families must exactly match the registered calibration families."
		)
	return {
		"fit": list(FIT_FAMILIES),
		"validation": list(VALIDATION_FAMILIES),
	}


def fit_beta_cpu(observations: Sequence[CalibrationObservation]) -> float:
	"""Fit the non-negative zero-intercept least-squares CPU coefficient in watts."""
	valid = [
		observation
		for observation in observations
		if observation.is_valid
		and observation.process_cpu_seconds is not None
		and observation.adjusted_energy_wh is not None
	]
	if not valid:
		raise CalibrationDataError("No valid calibration observations are available.")
	x_values = [item.process_cpu_seconds / 3600.0 for item in valid]
	y_values = [item.adjusted_energy_wh for item in valid]
	denominator = sum(value * value for value in x_values)
	if not math.isfinite(denominator) or denominator <= 0:
		raise CalibrationDataError("Calibration CPU-time inputs have no positive finite range.")
	beta = sum(x * y for x, y in zip(x_values, y_values, strict=True)) / denominator
	if not math.isfinite(beta) or beta <= 0:
		raise CalibrationDataError("Fitted CPU-energy coefficient must be finite and positive.")
	return float(beta)


def predict_energy_wh(beta_cpu_watts: object, process_cpu_seconds: object) -> float:
	"""Predict CPU energy with the registered zero-intercept formula."""
	if (
		isinstance(beta_cpu_watts, bool)
		or not isinstance(beta_cpu_watts, (int, float))
		or not math.isfinite(beta_cpu_watts)
		or beta_cpu_watts <= 0
	):
		raise CalibrationDataError("A finite positive calibrated coefficient is required.")
	if (
		isinstance(process_cpu_seconds, bool)
		or not isinstance(process_cpu_seconds, (int, float))
		or not math.isfinite(process_cpu_seconds)
		or process_cpu_seconds < 0
	):
		raise CalibrationDataError("Process CPU seconds must be finite and non-negative.")
	prediction = beta_cpu_watts * process_cpu_seconds / 3600.0
	if not math.isfinite(prediction) or prediction < 0:
		raise CalibrationDataError("Predicted energy is invalid.")
	return float(prediction)


def validate_model(
	beta_cpu_watts: object,
	fit_observations: Sequence[CalibrationObservation],
	validation_observations: Sequence[CalibrationObservation],
	noise_floor_wh: float,
) -> dict[str, Any]:
	"""Measure held-out error and apply the pre-registered acceptance criteria."""
	fit = _valid_observations(fit_observations)
	validation = _valid_observations(validation_observations)
	if len(validation) < _MIN_VALIDATION_SAMPLES:
		raise CalibrationDataError("At least two valid held-out observations are required.")
	if (
		not _finite_nonnegative(noise_floor_wh)
		or not _finite_positive(beta_cpu_watts)
	):
		raise CalibrationDataError("Coefficient and noise floor must be valid.")

	fit_range = [
		min(item.process_cpu_seconds for item in fit),
		max(item.process_cpu_seconds for item in fit),
	]
	actual = [item.adjusted_energy_wh for item in validation]
	predicted = [
		predict_energy_wh(beta_cpu_watts, item.process_cpu_seconds)
		for item in validation
	]
	if any(
		item.process_cpu_seconds < fit_range[0]
		or item.process_cpu_seconds > fit_range[1]
		for item in validation
	):
		in_range = False
	else:
		in_range = True

	errors = [prediction - target for prediction, target in zip(predicted, actual, strict=True)]
	absolute_errors = [abs(error) for error in errors]
	mae = statistics.fmean(absolute_errors)
	rmse = math.sqrt(statistics.fmean(error * error for error in errors))
	mean_target = statistics.fmean(actual)
	normalized_mae = mae / mean_target if mean_target > 0 else math.inf
	percentage_errors = [
		abs(error) / target
		for error, target in zip(errors, actual, strict=True)
		if target > noise_floor_wh * _RELATIVE_ERROR_NOISE_FLOOR_MULTIPLIER
	]
	median_ape = statistics.median(percentage_errors) if percentage_errors else math.inf
	p90_ape = _quantile(percentage_errors, 0.90) if percentage_errors else math.inf
	variance = statistics.pvariance(actual)
	r2_sufficient = variance > noise_floor_wh**2
	r2 = (
		1.0 - sum(error * error for error in errors) / sum(
			(target - mean_target) ** 2 for target in actual
		)
		if r2_sufficient
		else None
	)
	family_bias: dict[str, float] = {}
	family_passes = True
	for family in sorted({item.workload_family for item in validation}):
		family_indexes = [
			index for index, item in enumerate(validation)
			if item.workload_family == family
		]
		family_actual = [actual[index] for index in family_indexes]
		family_errors = [errors[index] for index in family_indexes]
		relative_bias = statistics.fmean(family_errors) / statistics.fmean(family_actual)
		family_bias[family] = relative_bias
		if abs(relative_bias) > 0.20:
			family_passes = False

	criteria = {
		"beta_finite_positive": math.isfinite(beta_cpu_watts) and beta_cpu_watts > 0,
		"predictions_finite_nonnegative": all(
			math.isfinite(value) and value >= 0 for value in predicted
		),
		"normalized_mae_at_most_20_percent": normalized_mae <= 0.20,
		"median_ape_at_most_20_percent": median_ape <= 0.20,
		"p90_ape_at_most_40_percent": p90_ape <= 0.40,
		"r2_at_least_0_80_when_sufficient": not r2_sufficient or (r2 is not None and r2 >= 0.80),
		"validation_cpu_time_within_fit_range": in_range,
		"no_family_bias_over_20_percent": family_passes,
	}
	return {
		"sample_count": len(validation),
		"fit_sample_count": len(fit),
		"mae_wh": mae,
		"rmse_wh": rmse,
		"normalized_mae": normalized_mae,
		"median_absolute_percentage_error": median_ape,
		"p90_absolute_percentage_error": p90_ape,
		"r2": r2,
		"r2_sufficient_variance": r2_sufficient,
		"fit_cpu_time_range_seconds": fit_range,
		"validation_cpu_time_range_seconds": [
			min(item.process_cpu_seconds for item in validation),
			max(item.process_cpu_seconds for item in validation),
		],
		"family_mean_relative_residual": family_bias,
		"criteria": criteria,
		"accepted": all(criteria.values()),
	}


def validate_record_payload(
	payload: object,
	expected_machine_metadata: dict[str, Any] | None = None,
) -> CalibrationRecord:
	"""Parse a record and reject invalid, unvalidated, or mismatched records."""
	if not isinstance(payload, dict):
		raise CalibrationDataError("Calibration record must be a JSON object.")
	try:
		record = CalibrationRecord(
			schema_version=payload["schema_version"],
			estimator_version=payload["estimator_version"],
			energy_status=payload["energy_status"],
			energy_source=payload["energy_source"],
			calibration_id=payload["calibration_id"],
			calibrated_at=payload["calibrated_at"],
			machine_metadata=payload["machine_metadata"],
			calibration_sample_count=payload["calibration_sample_count"],
			workload_family_split=payload["workload_family_split"],
			beta_cpu_watts=payload["beta_cpu_watts"],
			coefficient_units=payload["coefficient_units"],
			cpu_time_range_seconds=payload["cpu_time_range_seconds"],
			fit_sum_cpu_hours_squared=payload["fit_sum_cpu_hours_squared"],
			fit_sum_cpu_hours_energy_wh=payload["fit_sum_cpu_hours_energy_wh"],
			noise_floor_wh=payload["noise_floor_wh"],
			validation_metrics=payload["validation_metrics"],
			acceptance_result=payload["acceptance_result"],
			calibration_scope=payload["calibration_scope"],
			calibration_methodology=payload["calibration_methodology"],
			raw_study_reference=payload["raw_study_reference"],
		)
	except (KeyError, TypeError) as error:
		raise CalibrationDataError("Calibration record is incomplete or malformed.") from error

	if record.schema_version != SCHEMA_VERSION:
		raise CalibrationDataError("Unsupported calibration record schema.")
	if record.estimator_version != ESTIMATOR_VERSION:
		raise CalibrationDataError("Unsupported calibrated-energy estimator version.")
	if (
		record.energy_status != "estimated"
		or record.energy_source != "calibrated_process_cpu"
	):
		raise CalibrationDataError("Calibration energy provenance is invalid.")
	if (
		not isinstance(record.calibration_id, str)
		or not record.calibration_id
		or not isinstance(record.raw_study_reference, str)
		or not record.raw_study_reference
	):
		raise CalibrationDataError("Calibration identity and raw-study reference are required.")
	try:
		calibration_timestamp = datetime.fromisoformat(record.calibrated_at)
	except (TypeError, ValueError) as error:
		raise CalibrationDataError("Calibration timestamp is invalid.") from error
	if calibration_timestamp.tzinfo is None:
		raise CalibrationDataError("Calibration timestamp must include a timezone.")
	if not isinstance(record.machine_metadata, dict) or not record.machine_metadata:
		raise CalibrationDataError("Machine and CPU provenance is required.")
	if expected_machine_metadata is not None and record.machine_metadata != expected_machine_metadata:
		raise CalibrationDataError("Calibration record belongs to a different machine configuration.")
	if (
		isinstance(record.calibration_sample_count, bool)
		or not isinstance(record.calibration_sample_count, int)
		or record.calibration_sample_count != MIN_VALID_RUNS
	):
		raise CalibrationDataError("Calibration record does not meet the minimum sample count.")
	if record.workload_family_split != WORKLOAD_FAMILY_SPLIT:
		raise CalibrationDataError("Calibration record has an unregistered family split.")
	if (
		record.coefficient_units != "W (Wh per CPU-hour)"
		or not _finite_positive(record.beta_cpu_watts)
		or not _finite_positive(record.fit_sum_cpu_hours_squared)
		or not _finite_positive(record.fit_sum_cpu_hours_energy_wh)
		or not isinstance(record.cpu_time_range_seconds, list)
		or len(record.cpu_time_range_seconds) != 2
		or not all(_finite_nonnegative(value) for value in record.cpu_time_range_seconds)
		or record.cpu_time_range_seconds[0] > record.cpu_time_range_seconds[1]
		or not _finite_nonnegative(record.noise_floor_wh)
	):
		raise CalibrationDataError("Calibration coefficient or input range is invalid.")
	recomputed_beta = (
		record.fit_sum_cpu_hours_energy_wh
		/ record.fit_sum_cpu_hours_squared
	)
	if not math.isclose(
		record.beta_cpu_watts,
		recomputed_beta,
		rel_tol=1e-12,
		abs_tol=1e-12,
	):
		raise CalibrationDataError("Coefficient does not match the stored fit statistics.")
	if (
		record.calibration_scope != CALIBRATION_SCOPE
		or record.calibration_methodology != CALIBRATION_METHOD
	):
		raise CalibrationDataError("Calibration scope or methodology is not recognized.")
	if record.acceptance_result is not True:
		raise CalibrationDataError("Only an accepted calibration can be active.")
	metrics = record.validation_metrics
	if (
		not isinstance(metrics, dict)
		or metrics.get("accepted") is not True
		or metrics.get("sample_count") != 20
		or metrics.get("fit_sample_count") != 40
		or not isinstance(metrics.get("criteria"), dict)
		or not metrics["criteria"]
		or not all(value is True for value in metrics["criteria"].values())
	):
		raise CalibrationDataError("Calibration validation metrics do not pass acceptance.")
	for metric in (
		"mae_wh",
		"rmse_wh",
		"normalized_mae",
		"median_absolute_percentage_error",
		"p90_absolute_percentage_error",
	):
		if not _finite_nonnegative(metrics.get(metric)):
			raise CalibrationDataError(f"Calibration validation metric {metric} is invalid.")
	if (
		metrics["normalized_mae"] > 0.20
		or metrics["median_absolute_percentage_error"] > 0.20
	):
		raise CalibrationDataError("Calibration validation error exceeds acceptance thresholds.")
	if metrics["p90_absolute_percentage_error"] > 0.40:
		raise CalibrationDataError("Calibration 90th-percentile error exceeds its threshold.")
	if metrics.get("r2_sufficient_variance") and (
		not _finite_number(metrics.get("r2")) or metrics["r2"] < 0.80
	):
		raise CalibrationDataError("Calibration validation R-squared is below threshold.")
	family_bias = metrics.get("family_mean_relative_residual")
	if (
		not isinstance(family_bias, dict)
		or not family_bias
		or any(
			not _finite_number(value) or abs(value) > 0.20
			for value in family_bias.values()
		)
	):
		raise CalibrationDataError("Calibration family residual bias exceeds acceptance.")
	return record


def save_calibration_record(
	path: Path,
	record: CalibrationRecord,
) -> None:
	"""Atomically persist an accepted record; no default coefficients are stored."""
	validated = validate_record_payload(record.to_dict(), record.machine_metadata)
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary_path: Path | None = None
	try:
		with tempfile.NamedTemporaryFile(
			mode="w",
			encoding="utf-8",
			dir=path.parent,
			prefix=f".{path.name}.",
			suffix=".tmp",
			delete=False,
		) as temporary:
			temporary_path = Path(temporary.name)
			json.dump(validated.to_dict(), temporary, indent=2, sort_keys=True)
			temporary.write("\n")
			temporary.flush()
			os.fsync(temporary.fileno())
		os.replace(temporary_path, path)
	except Exception:
		if temporary_path is not None:
			temporary_path.unlink(missing_ok=True)
		raise


def load_calibration_record(
	path: Path,
	expected_machine_metadata: dict[str, Any] | None = None,
) -> CalibrationRecord:
	"""Load an active record only after full schema and acceptance validation."""
	try:
		with path.open(encoding="utf-8") as calibration_file:
			payload = json.load(calibration_file)
	except (OSError, UnicodeError, json.JSONDecodeError) as error:
		raise CalibrationDataError("Calibration record could not be read.") from error
	return validate_record_payload(payload, expected_machine_metadata)


def _valid_observations(
	observations: Sequence[CalibrationObservation],
) -> list[CalibrationObservation]:
	valid = [item for item in observations if item.is_valid]
	if not valid:
		raise CalibrationDataError("No valid observations are available.")
	for item in valid:
		if (
			item.process_cpu_seconds is None
			or item.adjusted_energy_wh is None
			or not _finite_positive(item.process_cpu_seconds)
			or not _finite_positive(item.adjusted_energy_wh)
		):
			raise CalibrationDataError("Calibration observations contain invalid inputs or targets.")
	return valid


def _quantile(values: Sequence[float], quantile: float) -> float:
	if not values:
		raise CalibrationDataError("Cannot calculate a quantile from no values.")
	ordered = sorted(values)
	position = (len(ordered) - 1) * quantile
	lower = math.floor(position)
	upper = math.ceil(position)
	if lower == upper:
		return float(ordered[lower])
	weight = position - lower
	return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def _finite_number(value: object) -> bool:
	return (
		not isinstance(value, bool)
		and isinstance(value, (int, float))
		and math.isfinite(value)
	)


def _finite_nonnegative(value: object) -> bool:
	return _finite_number(value) and value >= 0


def _finite_positive(value: object) -> bool:
	return _finite_number(value) and value > 0


def default_calibration_directory() -> Path:
	"""Return the machine-local calibration directory; require LOCALAPPDATA."""
	local_app_data = os.getenv("LOCALAPPDATA")
	if not local_app_data:
		raise CalibrationDataError("LOCALAPPDATA is required for machine-local calibration storage.")
	return Path(local_app_data) / "BudgetAwareAutoML" / "calibrations"


def current_machine_metadata() -> dict[str, Any]:
	"""Capture the same machine identity fields recorded by the calibration runner."""
	physical_count = psutil.cpu_count(logical=False)
	logical_count = psutil.cpu_count(logical=True)
	try:
		battery = psutil.sensors_battery()
	except (AttributeError, OSError):
		battery = None
	return {
		"machine_name": platform.node(),
		"platform": platform.platform(),
		"windows_release": platform.release(),
		"windows_version": platform.version(),
		"architecture": platform.machine(),
		"cpu_model": platform.processor(),
		"physical_cpu_count": physical_count,
		"logical_cpu_count": logical_count,
		"power_source": (
			"battery" if battery is not None and battery.power_plugged is False
			else "ac" if battery is not None and battery.power_plugged is True
			else "unknown"
		),
	}


def make_calibration_record(
	*,
	calibration_id: str,
	calibrated_at: str,
	machine_metadata: dict[str, Any],
	fit_observations: Sequence[CalibrationObservation],
	validation_observations: Sequence[CalibrationObservation],
	beta_cpu_watts: float,
	validation_metrics: dict[str, Any],
	noise_floor_wh: float,
	raw_study_reference: str,
) -> CalibrationRecord:
	"""Build the record payload after the separate acceptance check has passed."""
	fit = _valid_observations(fit_observations)
	validation = _valid_observations(validation_observations)
	_validate_registered_observations(fit, validation)
	fitted_beta = fit_beta_cpu(fit)
	if not math.isclose(beta_cpu_watts, fitted_beta, rel_tol=1e-12, abs_tol=1e-12):
		raise CalibrationDataError("Coefficient was not fitted from the calibration observations.")
	recomputed_metrics = validate_model(
		fitted_beta,
		fit,
		validation,
		noise_floor_wh,
	)
	if (
		validation_metrics.get("accepted") is not True
		or recomputed_metrics.get("accepted") is not True
	):
		raise CalibrationDataError("A failed validation result cannot create a calibration record.")
	fit_inputs = [item.process_cpu_seconds for item in fit]
	cpu_hours = [value / 3600.0 for value in fit_inputs]
	sum_x_squared = sum(value * value for value in cpu_hours)
	sum_x_energy = sum(
		value * item.adjusted_energy_wh
		for value, item in zip(cpu_hours, fit, strict=True)
	)
	return CalibrationRecord(
		schema_version=SCHEMA_VERSION,
		estimator_version=ESTIMATOR_VERSION,
		energy_status="estimated",
		energy_source="calibrated_process_cpu",
		calibration_id=calibration_id,
		calibrated_at=calibrated_at,
		machine_metadata=machine_metadata,
		calibration_sample_count=len(fit) + len(validation),
		workload_family_split={
			"fit": list(FIT_FAMILIES),
			"validation": list(VALIDATION_FAMILIES),
		},
		beta_cpu_watts=beta_cpu_watts,
		coefficient_units="W (Wh per CPU-hour)",
		cpu_time_range_seconds=[
			min(fit_inputs),
			max(fit_inputs),
		],
		fit_sum_cpu_hours_squared=sum_x_squared,
		fit_sum_cpu_hours_energy_wh=sum_x_energy,
		noise_floor_wh=noise_floor_wh,
		validation_metrics=recomputed_metrics,
		acceptance_result=True,
		calibration_scope=CALIBRATION_SCOPE,
		calibration_methodology=CALIBRATION_METHOD,
		raw_study_reference=raw_study_reference,
	)


def _validate_registered_observations(
	fit: Sequence[CalibrationObservation],
	validation: Sequence[CalibrationObservation],
) -> None:
	if len(fit) != 40 or len(validation) != 20:
		raise CalibrationDataError("Calibration requires 40 fit and 20 validation observations.")
	for family, observations in (
		*((family, fit) for family in FIT_FAMILIES),
		*((family, validation) for family in VALIDATION_FAMILIES),
	):
		family_rows = [item for item in observations if item.workload_family == family]
		if sorted(item.repetition for item in family_rows) != list(range(1, 11)):
			raise CalibrationDataError(
				f"Calibration family {family} must have repetitions 1 through 10."
			)
	if any(item.workload_family not in FIT_FAMILIES for item in fit):
		raise CalibrationDataError("Held-out workload families cannot enter model fitting.")
	if any(item.workload_family not in VALIDATION_FAMILIES for item in validation):
		raise CalibrationDataError("Fit workload families cannot enter held-out validation.")
