"""Validated current-process CPU-energy fallback."""

from __future__ import annotations

import logging
import math
from numbers import Real
from pathlib import Path
import threading

import psutil

from .calibrated_energy import (
	CALIBRATION_SCOPE,
	CalibrationDataError,
	CalibrationRecord,
	current_machine_metadata,
	default_calibration_directory,
	load_calibration_record,
	predict_energy_wh,
)
from .models import RunTelemetry


LOGGER = logging.getLogger("automl.telemetry")
_CHILD_MONITOR_INTERVAL_SECONDS = 0.02


class CalibratedProcessEnergySource:
	"""Estimate current-process CPU energy using an accepted local calibration."""

	def __init__(self, calibration_path: Path | None = None) -> None:
		self._calibration_path = calibration_path
		self._record: CalibrationRecord | None = None
		self._process: psutil.Process | None = None
		self._start_cpu_seconds: float | None = None
		self._child_detected = False
		self._monitor_errors: list[str] = []
		self._monitor_stop = threading.Event()
		self._monitor: threading.Thread | None = None
		self._start_attempted = False
		self._started = False
		self._stop_attempted = False
		self._unavailability_reason: str | None = None
		self._result = RunTelemetry.unavailable()

	def start(self) -> None:
		"""Load a validated record and begin current-process measurement."""
		if self._start_attempted or self._stop_attempted:
			return
		self._start_attempted = True
		try:
			record_path = self._calibration_path
			if record_path is None:
				record_path = default_calibration_directory() / "active.json"
			self._record = load_calibration_record(
				record_path,
				expected_machine_metadata=current_machine_metadata(),
			)
		except (CalibrationDataError, OSError, psutil.Error) as error:
			self._disable_for_run(error)
			return

		try:
			self._process = psutil.Process()
			self._start_cpu_seconds = self._read_cpu_seconds()
			if self._process.children(recursive=True):
				raise CalibrationDataError(
					"Child processes are active; calibrated current-process scope cannot be established."
				)
			self._monitor = threading.Thread(
				target=self._monitor_children,
				name="automl-calibrated-energy-child-monitor",
				daemon=True,
			)
			self._monitor.start()
			self._started = True
		except (CalibrationDataError, OSError, psutil.Error, RuntimeError) as error:
			self._disable_for_run(error)

	@property
	def unavailability_reason(self) -> str | None:
		"""Return why this optional source was disabled for the current run."""
		return self._unavailability_reason

	def _disable_for_run(self, error: Exception) -> None:
		cause = error.__cause__
		reason = f"{type(error).__name__}: {error}"
		if cause is not None:
			reason = f"{reason} (caused by {type(cause).__name__}: {cause})"
		self._unavailability_reason = reason
		LOGGER.warning(
			"Optional calibrated process-energy source disabled: %s",
			reason,
		)

	def stop(self) -> None:
		"""Finalize once and publish only in-range validated CPU-time estimates."""
		if not self._started or self._stop_attempted:
			return
		self._stop_attempted = True
		self._started = False
		self._monitor_stop.set()
		if self._monitor is not None:
			try:
				self._monitor.join(timeout=1.0)
				if self._monitor.is_alive():
					self._monitor_errors.append("Child-process monitor did not stop promptly.")
			except Exception as error:
				self._monitor_errors.append(
					f"{type(error).__name__}: {error}"
				)

		self._result = self._measure_interval()

	def checkpoint(self) -> RunTelemetry:
		"""Finish one CPU-time interval and continue from its ending baseline."""
		if not self._started or self._stop_attempted:
			return RunTelemetry.unavailable()
		self._result = self._measure_interval(reset_baseline=True)
		return self._result

	def _measure_interval(self, *, reset_baseline: bool = False) -> RunTelemetry:
		try:
			end_cpu_seconds = self._read_cpu_seconds()
			start_cpu_seconds = self._start_cpu_seconds
			record = self._record
			if start_cpu_seconds is None:
				if reset_baseline:
					self._start_cpu_seconds = end_cpu_seconds
				raise CalibrationDataError("Current-process CPU-time baseline is unavailable.")
			cpu_seconds = end_cpu_seconds - start_cpu_seconds
			if reset_baseline:
				self._start_cpu_seconds = end_cpu_seconds
			if self._child_detected or self._monitor_errors or record is None:
				reasons = []
				if self._child_detected:
					reasons.append("a child process was detected")
				if self._monitor_errors:
					reasons.append(f"child monitoring failed: {'; '.join(self._monitor_errors)}")
				if record is None:
					reasons.append("the calibration is unavailable")
				raise CalibrationDataError(
					"Current-process scope could not be verified "
					f"({'; '.join(reasons)})."
				)
			if not math.isfinite(cpu_seconds) or cpu_seconds < 0:
				raise CalibrationDataError(
					"Current-process CPU-time delta must be finite and non-negative."
				)
			minimum, maximum = record.cpu_time_range_seconds
			if cpu_seconds < minimum or cpu_seconds > maximum:
				raise CalibrationDataError(
					"Current-process CPU-time delta is outside the validated calibration range."
				)
			energy_wh = predict_energy_wh(record.beta_cpu_watts, cpu_seconds)
			cpu_model = record.machine_metadata.get("cpu_model", "unknown CPU")
			self._result = RunTelemetry(
				energy_wh=energy_wh,
				energy_status="estimated",
				energy_source="calibrated_process_cpu",
				energy_scope=CALIBRATION_SCOPE,
				energy_method=(
					f"Calibration {record.calibration_id} "
					f"({record.estimator_version}); CPU-time-based model "
					f"energy_Wh = beta_cpu_W * process_cpu_seconds / 3600; "
					f"beta_cpu={record.beta_cpu_watts:g} W; CPU {cpu_model}; "
					f"process CPU time={cpu_seconds:g} s within validated range "
					f"[{minimum:g}, {maximum:g}] s; coefficient units "
					f"{record.coefficient_units}."
				),
			)
			return self._result
		except Exception:
			LOGGER.warning(
				"Calibrated process-energy result is unavailable.",
				exc_info=True,
			)
			if reset_baseline and self._start_cpu_seconds is not None:
				try:
					self._start_cpu_seconds = self._read_cpu_seconds()
				except Exception:
					self._start_cpu_seconds = None
			self._result = RunTelemetry.unavailable()
			return self._result

	def result(self) -> RunTelemetry:
		"""Return the validated estimate, or explicit unavailability."""
		return self._result

	def _read_cpu_seconds(self) -> float:
		if self._process is None:
			raise CalibrationDataError("Current process is unavailable.")
		cpu_times = self._process.cpu_times()
		value = cpu_times.user + cpu_times.system
		if (
			isinstance(value, bool)
			or not isinstance(value, Real)
			or not math.isfinite(value)
			or value < 0
		):
			raise CalibrationDataError("Current-process CPU-time counter is invalid.")
		return float(value)

	def _monitor_children(self) -> None:
		try:
			while not self._monitor_stop.is_set():
				if self._process is None:
					raise CalibrationDataError("Current process is unavailable.")
				if self._process.children(recursive=True):
					self._child_detected = True
				if self._monitor_stop.wait(_CHILD_MONITOR_INTERVAL_SECONDS):
					return
		except Exception as error:
			self._monitor_errors.append(f"{type(error).__name__}: {error}")
