"""Best-effort process telemetry collection for one training run."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
import logging
import threading
import time

import psutil

from .calibrated_process_energy import CalibratedProcessEnergySource
from .energy import WindowsEmiEnergySource
from .energy_source import EnergySource
from .models import RunTelemetry, TelemetryStatus


LOGGER = logging.getLogger("automl.telemetry")


class RunTelemetryCollector:
	"""Collect best-effort process telemetry without affecting training outcomes."""

	MEMORY_SAMPLE_INTERVAL_SECONDS = 0.1
	_MEGABYTE = 1024 * 1024

	def __init__(self, energy_sources: Sequence[EnergySource] | None = None) -> None:
		self._process: psutil.Process | None = None
		self._started_at: float | None = None
		self._start_cpu_time: float | None = None
		self._segment_started_at: float | None = None
		self._segment_start_cpu_time: float | None = None
		self._peak_rss_bytes: int | None = None
		self._memory_sample_count = 0
		self._memory_error_reported = False
		self._cpu_error_reported = False
		self._lock = threading.Lock()
		self._stop_event = threading.Event()
		self._sampler: threading.Thread | None = None
		self._stopped = False
		self._has_checkpointed = False
		self._summary = RunTelemetry.unavailable()
		if energy_sources is None:
			energy_sources = [
				WindowsEmiEnergySource(),
				CalibratedProcessEnergySource(),
			]
		self._energy_sources = tuple(energy_sources)
		self._energy_source_started = [False] * len(self._energy_sources)
		self._energy_segments: list[list[RunTelemetry]] = [
			[] for _ in self._energy_sources
		]

	def start(self) -> None:
		"""Start collection; unavailable process metrics do not raise."""
		if self._started_at is not None or self._stopped:
			return
		try:
			self._started_at = time.monotonic()
		except Exception:
			LOGGER.warning("Could not start telemetry wall-time measurement.", exc_info=True)
			return

		try:
			self._process = psutil.Process()
		except Exception:
			LOGGER.warning("Could not access the current process for telemetry.", exc_info=True)
		if self._process is not None:
			self._start_cpu_time = self._read_cpu_time()
			self._segment_start_cpu_time = self._start_cpu_time
			self._sample_memory()
			self._sampler = threading.Thread(
				target=self._sample_memory_until_stopped,
				name="automl-resource-telemetry",
				daemon=True,
			)
			try:
				self._sampler.start()
			except Exception:
				LOGGER.warning("Could not start process-memory sampling.", exc_info=True)
				self._sampler = None
		self._segment_started_at = self._started_at
		for index, energy_source in enumerate(self._energy_sources):
			try:
				energy_source.start()
				self._energy_source_started[index] = True
			except Exception:
				LOGGER.warning("Energy telemetry source could not be started.", exc_info=True)

	def snapshot(self) -> RunTelemetry:
		"""Return a current snapshot while collection continues."""
		if self._stopped:
			return self._summary
		self._sample_memory()
		self._summary = self._build_summary()
		return self._summary

	def checkpoint(self) -> RunTelemetry:
		"""Complete one non-overlapping interval and continue the same session."""
		if self._started_at is None or self._stopped:
			return RunTelemetry.unavailable()
		self._has_checkpointed = True
		energy_result = self._collect_energy_checkpoint()
		interval, ended_at, end_cpu_time = self._build_interval_summary(energy_result)
		self._segment_started_at = ended_at
		self._segment_start_cpu_time = end_cpu_time
		return interval

	def stop(self) -> RunTelemetry:
		"""Stop collection and return its final summary; repeated calls are safe."""
		if self._stopped:
			return self._summary
		self._stopped = True
		self._stop_event.set()
		energy_result = self._collect_energy_result()
		if self._sampler is not None:
			try:
				self._sampler.join(timeout=0.2)
				if self._sampler.is_alive():
					LOGGER.warning("Process-memory telemetry sampler did not stop promptly.")
			except Exception:
				LOGGER.warning("Could not stop process-memory sampling cleanly.", exc_info=True)
		self._sample_memory()
		self._summary = replace(
			self._build_summary(),
			energy_wh=energy_result.energy_wh,
			energy_status=energy_result.energy_status,
			energy_source=energy_result.energy_source,
			energy_unavailable_source=energy_result.energy_unavailable_source,
			energy_unavailable_reason=energy_result.energy_unavailable_reason,
			energy_fallback_source=energy_result.energy_fallback_source,
			energy_scope=energy_result.energy_scope,
			energy_method=energy_result.energy_method,
		)
		return self._summary

	def _collect_energy_result(self) -> RunTelemetry:
		stopped = [False] * len(self._energy_sources)
		for index, (energy_source, started) in enumerate(
			zip(self._energy_sources, self._energy_source_started, strict=True)
		):
			if not started:
				continue
			try:
				energy_source.stop()
				stopped[index] = True
			except Exception:
				LOGGER.warning("Energy telemetry source could not be finalized.", exc_info=True)

		for index, (energy_source, started) in enumerate(
			zip(self._energy_sources, self._energy_source_started, strict=True)
		):
			if not started:
				continue
			if not stopped[index]:
				if self._has_checkpointed and callable(
					getattr(energy_source, "checkpoint", None)
				):
					self._energy_segments[index].append(RunTelemetry.unavailable())
				continue
			try:
				energy_result = energy_source.result()
				if self._has_checkpointed and callable(
					getattr(energy_source, "checkpoint", None)
				):
					self._energy_segments[index].append(energy_result)
					energy_result = self._aggregate_energy_segments(
						self._energy_segments[index]
					)
				if (
					energy_result.energy_wh is not None
					and energy_result.energy_status != "unavailable"
				):
					return self._add_calibration_diagnostic(energy_result)
			except Exception:
				LOGGER.warning("Energy telemetry source result is unavailable.", exc_info=True)
				if self._has_checkpointed and callable(
					getattr(energy_source, "checkpoint", None)
				):
					self._energy_segments[index].append(RunTelemetry.unavailable())
		return self._add_calibration_diagnostic(RunTelemetry.unavailable())

	def _collect_energy_checkpoint(self) -> RunTelemetry:
		selected_result = RunTelemetry.unavailable()
		for index, (energy_source, started) in enumerate(zip(
			self._energy_sources,
			self._energy_source_started,
			strict=True,
		)):
			if not started:
				continue
			checkpoint = getattr(energy_source, "checkpoint", None)
			if not callable(checkpoint):
				continue
			try:
				energy_result = checkpoint()
				self._energy_segments[index].append(energy_result)
				if (
					selected_result.energy_wh is None
					and energy_result.energy_wh is not None
					and energy_result.energy_status != "unavailable"
				):
					selected_result = energy_result
			except Exception:
				LOGGER.warning("Energy telemetry interval is unavailable.", exc_info=True)
				self._energy_segments[index].append(RunTelemetry.unavailable())
		return self._add_calibration_diagnostic(selected_result)

	def _add_calibration_diagnostic(self, result: RunTelemetry) -> RunTelemetry:
		for energy_source in self._energy_sources:
			reason = getattr(energy_source, "unavailability_reason", None)
			if not isinstance(reason, str) or not reason:
				continue
			fallback_source = (
				result.energy_source
				if result.energy_wh is not None
				and result.energy_status != "unavailable"
				and result.energy_source != "calibrated_process_cpu"
				else None
			)
			return replace(
				result,
				energy_unavailable_source="calibrated_process_cpu",
				energy_unavailable_reason=reason,
				energy_fallback_source=fallback_source,
			)
		return result

	@staticmethod
	def _aggregate_energy_segments(segments: list[RunTelemetry]) -> RunTelemetry:
		if not segments or any(
			segment.energy_wh is None
			or segment.energy_status == "unavailable"
			for segment in segments
		):
			return RunTelemetry.unavailable()
		last_segment = segments[-1]
		status = (
			last_segment.energy_status
			if all(segment.energy_status == last_segment.energy_status for segment in segments)
			else "estimated"
		)
		return replace(
			last_segment,
			energy_wh=sum(segment.energy_wh for segment in segments if segment.energy_wh is not None),
			energy_status=status,
			energy_method=(
				"Whole-workflow energy is the sum of sequential non-overlapping "
				f"segments. {last_segment.energy_method}"
			),
		)

	def _build_interval_summary(
		self,
		energy_result: RunTelemetry,
	) -> tuple[RunTelemetry, float | None, float | None]:
		started_at = self._segment_started_at
		ended_at: float | None = None
		wall_time: float | None = None
		wall_status: TelemetryStatus = "unavailable"
		try:
			ended_at = time.monotonic()
			if started_at is not None:
				wall_time = max(0.0, ended_at - started_at)
				wall_status = "measured"
		except Exception:
			LOGGER.warning("Could not read telemetry interval wall time.", exc_info=True)

		end_cpu_time = self._read_cpu_time()
		start_cpu_time = self._segment_start_cpu_time
		cpu_time: float | None = None
		cpu_status: TelemetryStatus = "unavailable"
		if start_cpu_time is not None and end_cpu_time is not None:
			cpu_time = max(0.0, end_cpu_time - start_cpu_time)
			cpu_status = "calculated"

		cpu_utilization: float | None = None
		cpu_utilization_status: TelemetryStatus = "unavailable"
		if cpu_time is not None and wall_time is not None and wall_time > 0:
			cpu_utilization = cpu_time / wall_time * 100.0
			cpu_utilization_status = "calculated"

		telemetry = replace(
			RunTelemetry.unavailable(),
			wall_time_seconds=wall_time,
			cpu_time_seconds=cpu_time,
			cpu_utilization_percent=cpu_utilization,
			wall_time_status=wall_status,
			cpu_time_status=cpu_status,
			cpu_utilization_status=cpu_utilization_status,
			energy_wh=energy_result.energy_wh,
			energy_status=energy_result.energy_status,
			energy_source=energy_result.energy_source,
			energy_unavailable_source=energy_result.energy_unavailable_source,
			energy_unavailable_reason=energy_result.energy_unavailable_reason,
			energy_fallback_source=energy_result.energy_fallback_source,
			energy_scope=energy_result.energy_scope,
			energy_method=energy_result.energy_method,
		)
		return telemetry, ended_at, end_cpu_time

	def summary(self) -> RunTelemetry:
		"""Return the latest summary without stopping collection."""
		return self._summary if self._stopped else self.snapshot()

	def _sample_memory_until_stopped(self) -> None:
		while not self._stop_event.wait(self.MEMORY_SAMPLE_INTERVAL_SECONDS):
			self._sample_memory()

	def _sample_memory(self) -> None:
		if self._process is None:
			return
		try:
			rss_bytes = int(self._process.memory_info().rss)
			if rss_bytes < 0:
				raise ValueError("Process RSS was negative.")
		except Exception:
			if not self._memory_error_reported:
				LOGGER.warning("Could not read current-process RSS for telemetry.", exc_info=True)
				self._memory_error_reported = True
			return
		with self._lock:
			self._peak_rss_bytes = max(self._peak_rss_bytes or rss_bytes, rss_bytes)
			self._memory_sample_count += 1

	def _read_cpu_time(self) -> float | None:
		if self._process is None:
			return None
		try:
			times = self._process.cpu_times()
			return float(times.user + times.system)
		except Exception:
			if not self._cpu_error_reported:
				LOGGER.warning("Could not read current-process CPU time for telemetry.", exc_info=True)
				self._cpu_error_reported = True
			return None

	def _build_summary(self) -> RunTelemetry:
		wall_time: float | None = None
		wall_status: TelemetryStatus = "unavailable"
		if self._started_at is not None:
			try:
				wall_time = max(0.0, time.monotonic() - self._started_at)
				wall_status = "measured"
			except Exception:
				LOGGER.warning("Could not read telemetry wall time.", exc_info=True)

		cpu_time: float | None = None
		cpu_status: TelemetryStatus = "unavailable"
		current_cpu_time = self._read_cpu_time()
		if self._start_cpu_time is not None and current_cpu_time is not None:
			cpu_time = max(0.0, current_cpu_time - self._start_cpu_time)
			cpu_status = "calculated"

		with self._lock:
			peak_rss_bytes = self._peak_rss_bytes
			memory_samples = self._memory_sample_count
		peak_memory = (
			peak_rss_bytes / self._MEGABYTE if peak_rss_bytes is not None else None
		)
		peak_memory_status: TelemetryStatus = (
			"calculated" if peak_memory is not None else "unavailable"
		)

		cpu_utilization: float | None = None
		cpu_utilization_status: TelemetryStatus = "unavailable"
		if cpu_time is not None and wall_time is not None and wall_time > 0:
			cpu_utilization = cpu_time / wall_time * 100.0
			cpu_utilization_status = "calculated"

		return RunTelemetry(
			wall_time_seconds=wall_time,
			cpu_time_seconds=cpu_time,
			peak_memory_mb=peak_memory,
			cpu_utilization_percent=cpu_utilization,
			wall_time_status=wall_status,
			cpu_time_status=cpu_status,
			peak_memory_status=peak_memory_status,
			cpu_utilization_status=cpu_utilization_status,
			memory_sample_count=memory_samples,
		)
