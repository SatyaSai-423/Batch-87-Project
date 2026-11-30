"""CodeCarbon-backed process-attributed CPU energy estimation."""

from __future__ import annotations

import importlib.metadata
import logging
import math
from numbers import Real

from .models import RunTelemetry


LOGGER = logging.getLogger("automl.telemetry")


class CodeCarbonEnergySource:
	"""Estimate process-attributed CPU energy using CodeCarbon's CPU-load model."""

	DEFAULT_SAMPLING_INTERVAL_SECONDS = 1.0
	_CODECARBON_VERSION = "3.3.2"

	def __init__(
		self,
		sampling_interval_seconds: float = DEFAULT_SAMPLING_INTERVAL_SECONDS,
	) -> None:
		self._sampling_interval_seconds = sampling_interval_seconds
		self._tracker = None
		self._start_attempted = False
		self._started = False
		self._stop_attempted = False
		self._result = RunTelemetry.unavailable()

	def start(self) -> None:
		"""Start best-effort process energy estimation without publishing a result."""
		if self._start_attempted or self._stop_attempted:
			return
		self._start_attempted = True

		if (
			not isinstance(self._sampling_interval_seconds, Real)
			or isinstance(self._sampling_interval_seconds, bool)
			or not math.isfinite(self._sampling_interval_seconds)
			or self._sampling_interval_seconds <= 0
		):
			LOGGER.warning("CodeCarbon energy sampling interval is invalid.")
			return

		try:
			from codecarbon import OfflineEmissionsTracker

			version = importlib.metadata.version("codecarbon")
			if version != self._CODECARBON_VERSION:
				LOGGER.warning(
					"CodeCarbon energy source requires version %s; found %s.",
					self._CODECARBON_VERSION,
					version,
				)
				return

			tracker = OfflineEmissionsTracker(
				country_iso_code="USA",
				tracking_mode="process",
				output_methods=[],
				emissions_endpoint=None,
				force_mode_cpu_load=True,
				measure_power_secs=float(self._sampling_interval_seconds),
			)
			self._tracker = tracker
			tracker.start()
			if getattr(tracker, "_start_time", None) is None:
				LOGGER.warning("CodeCarbon tracker did not start successfully.")
				return
			self._started = True
		except Exception:
			LOGGER.warning("Could not start CodeCarbon energy tracking.", exc_info=True)

	def stop(self) -> None:
		"""Stop tracking once and retain only verified process CPU energy."""
		if not self._started or self._stop_attempted:
			return
		self._stop_attempted = True
		self._started = False

		try:
			self._tracker.stop()
			self._result = self._build_result()
		except Exception:
			LOGGER.warning("Could not finalize CodeCarbon energy tracking.", exc_info=True)
			self._result = RunTelemetry.unavailable()

	def result(self) -> RunTelemetry:
		"""Return verified energy only after a successfully completed tracking run."""
		if not self._stop_attempted:
			return RunTelemetry.unavailable()
		return self._result

	def _build_result(self) -> RunTelemetry:
		tracker = self._tracker
		final_data = getattr(tracker, "final_emissions_data", None)
		if final_data is None:
			return self._unavailable("CodeCarbon final emissions data is missing.")

		try:
			cpu = self._verified_cpu_load_hardware(tracker, final_data)
			cpu_energy_kwh = getattr(final_data, "cpu_energy", None)
			if (
				not isinstance(cpu_energy_kwh, Real)
				or isinstance(cpu_energy_kwh, bool)
				or not math.isfinite(cpu_energy_kwh)
				or cpu_energy_kwh < 0
			):
				return self._unavailable("CodeCarbon CPU energy is invalid.")

			energy_wh = float(cpu_energy_kwh) * 1000.0
			if not math.isfinite(energy_wh):
				return self._unavailable("Converted CodeCarbon CPU energy is invalid.")

			tdp_per_cpu_watts = self._verified_tdp_per_cpu(cpu, tracker, final_data)
			physical_cpu_count = tracker._conf["cpu_physical_count"]
			total_tdp_watts = float(tdp_per_cpu_watts) * physical_cpu_count
			cpu_model = cpu._model.strip()
			method = (
				f"CodeCarbon {self._CODECARBON_VERSION}; process tracking; "
				f"CPU-load/TDP software estimation; sampling interval "
				f"{self._sampling_interval_seconds:g} s; CPU model {cpu_model}; "
				f"matched TDP {tdp_per_cpu_watts:g} W per physical CPU "
				f"({total_tdp_watts:g} W total across {physical_cpu_count} "
				"physical CPU(s))."
			)
			return RunTelemetry(
				energy_wh=energy_wh,
				energy_status="estimated",
				energy_source="codecarbon_cpu_load",
				energy_scope="process-attributed CPU energy",
				energy_method=method,
			)
		except Exception:
			LOGGER.warning(
				"Could not verify CodeCarbon CPU energy provenance.", exc_info=True
			)
			return RunTelemetry.unavailable()

	@staticmethod
	def _verified_cpu_load_hardware(tracker, final_data):
		from codecarbon.external.hardware import MODE_CPU_LOAD

		hardware = getattr(tracker, "_hardware", ())
		cpus = [
			item
			for item in hardware
			if getattr(item, "_mode", None) == MODE_CPU_LOAD
		]
		if len(cpus) != 1:
			raise ValueError("The active CPU-load estimation backend was not verified.")

		cpu = cpus[0]
		if getattr(cpu, "_tracking_mode", None) != "process":
			raise ValueError("CodeCarbon CPU hardware is not in process mode.")
		if getattr(cpu, "_is_generic_tdp", True):
			raise ValueError("CodeCarbon is using a generic rather than matched TDP.")

		model = getattr(cpu, "_model", None)
		final_model = getattr(final_data, "cpu_model", None)
		if (
			not isinstance(model, str)
			or not model.strip()
			or model.strip().lower() in {"unknown", "unknown cpu"}
			or final_model != model
		):
			raise ValueError("CodeCarbon did not provide a verified CPU model.")
		return cpu

	@staticmethod
	def _verified_tdp_per_cpu(cpu, tracker, final_data) -> float:
		from codecarbon.core import cpu as cpu_module
		from codecarbon.core.hardware_cache import get_cached_tdp

		model = cpu._model.strip()
		tdp_info = get_cached_tdp(cpu_module)
		tdp_watts = tdp_info._get_cpu_power_from_registry(model)
		if (
			not isinstance(tdp_watts, Real)
			or isinstance(tdp_watts, bool)
			or not math.isfinite(tdp_watts)
			or tdp_watts <= 0
		):
			raise ValueError("CodeCarbon has no matched CPU TDP for the detected model.")
		if (
			getattr(tdp_info, "model", None) != model
			or not isinstance(getattr(tdp_info, "tdp", None), Real)
			or isinstance(tdp_info.tdp, bool)
			or not math.isfinite(tdp_info.tdp)
			or not math.isclose(
				tdp_info.tdp, float(tdp_watts), rel_tol=1e-6, abs_tol=1e-6
			)
		):
			raise ValueError("CodeCarbon's cached TDP is not the matched model TDP.")

		physical_cpu_count = tracker._conf["cpu_physical_count"]
		if (
			not isinstance(physical_cpu_count, Real)
			or isinstance(physical_cpu_count, bool)
			or not math.isfinite(physical_cpu_count)
			or physical_cpu_count <= 0
		):
			raise ValueError("CodeCarbon physical CPU count is invalid.")

		configured_tdp = getattr(cpu, "_tdp", None)
		expected_tdp = float(tdp_watts) * physical_cpu_count
		if (
			not isinstance(configured_tdp, Real)
			or isinstance(configured_tdp, bool)
			or not math.isfinite(configured_tdp)
			or not math.isclose(
				configured_tdp, expected_tdp, rel_tol=1e-6, abs_tol=1e-6
			)
		):
			raise ValueError("CodeCarbon CPU TDP does not match the local CPU registry.")

		if getattr(final_data, "tracking_mode", None) != "process":
			raise ValueError("Final CodeCarbon data does not report process tracking.")
		return float(tdp_watts)

	@staticmethod
	def _unavailable(message: str) -> RunTelemetry:
		LOGGER.warning("%s", message)
		return RunTelemetry.unavailable()
