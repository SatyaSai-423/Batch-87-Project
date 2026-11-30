"""Structured run-level telemetry result types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


TelemetryStatus = Literal["measured", "calculated", "estimated", "unavailable"]


@dataclass(frozen=True)
class RunTelemetry:
	"""Structured run-level measurements and their provenance."""

	wall_time_seconds: float | None = None
	cpu_time_seconds: float | None = None
	peak_memory_mb: float | None = None
	cpu_utilization_percent: float | None = None
	energy_wh: float | None = None
	carbon_gco2e: float | None = None
	wall_time_status: TelemetryStatus = "unavailable"
	cpu_time_status: TelemetryStatus = "unavailable"
	peak_memory_status: TelemetryStatus = "unavailable"
	cpu_utilization_status: TelemetryStatus = "unavailable"
	energy_status: TelemetryStatus = "unavailable"
	energy_source: str = "none"
	energy_unavailable_source: str | None = None
	energy_unavailable_reason: str | None = None
	energy_fallback_source: str | None = None
	energy_scope: str = "unavailable"
	carbon_status: TelemetryStatus = "unavailable"
	carbon_intensity_value: float | None = None
	carbon_intensity_unit: str | None = None
	carbon_intensity_gco2e_per_kwh: float | None = None
	carbon_intensity_source: str | None = None
	carbon_intensity_region: str | None = None
	carbon_calculation_method: str = "unavailable"
	carbon_underlying_energy_status: TelemetryStatus = "unavailable"
	carbon_underlying_energy_source: str = "none"
	carbon_underlying_energy_scope: str = "unavailable"
	carbon_unavailable_reason: str | None = (
		"Carbon intensity is not configured."
	)
	wall_time_method: str = "Monotonic clock delta."
	cpu_time_method: str = "Current-process user and system CPU time counter delta."
	peak_memory_method: str = (
		"Maximum current-process RSS sampled at run start/end and every 100 ms; "
		"shorter peaks may be missed."
	)
	cpu_utilization_method: str = (
		"Calculated as current-process CPU time divided by wall time; may exceed "
		"100% when multiple threads run concurrently."
	)
	energy_method: str = "unavailable"
	carbon_method: str = "Unavailable: carbon intensity is not configured."
	source: str = "psutil.Process"
	process_scope: str = (
		"Current-process aggregate, including concurrent in-process activity; "
		"child-process usage is excluded."
	)
	memory_sample_count: int = 0

	@classmethod
	def unavailable(cls) -> RunTelemetry:
		"""Return a summary that explicitly marks every measurement unavailable."""
		return cls()
