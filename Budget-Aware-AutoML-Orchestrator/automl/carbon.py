"""Carbon-equivalent calculations based on measured or estimated energy."""

from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from numbers import Real
from typing import Any, Literal, Mapping


CarbonStatus = Literal["calculated", "unavailable"]
_INTENSITY_TO_GRAMS = {
	"gCO2e/kWh": 1.0,
	"kgCO2e/kWh": 1000.0,
}


@dataclass(frozen=True)
class CarbonIntensity:
	"""Configured carbon intensity and its declared provenance."""

	value: float | None
	unit: str | None
	source: str | None
	region: str | None = None
	unavailable_reason: str | None = None

	@property
	def available(self) -> bool:
		return self.value is not None

	def __post_init__(self) -> None:
		if self.value is None:
			if self.unit is not None:
				raise ValueError("An unavailable carbon intensity cannot include a unit.")
			return
		_validate_non_negative(self.value, "Carbon intensity")
		if self.unit not in _INTENSITY_TO_GRAMS:
			raise ValueError(
				"Carbon intensity unit must be gCO2e/kWh or kgCO2e/kWh."
			)
		if not self.source:
			raise ValueError("An available carbon intensity requires a source label.")

	@property
	def value_gco2e_per_kwh(self) -> float | None:
		if self.value is None or self.unit is None:
			return None
		return self.value * _INTENSITY_TO_GRAMS[self.unit]

	@classmethod
	def from_environment(cls) -> CarbonIntensity:
		"""Read an explicitly configured intensity; never supply a default factor."""
		raw_value = os.getenv("CARBON_INTENSITY_VALUE", "").strip()
		raw_unit = os.getenv("CARBON_INTENSITY_UNIT", "").strip()
		raw_source = os.getenv("CARBON_INTENSITY_SOURCE", "").strip()
		raw_region = os.getenv("CARBON_INTENSITY_REGION", "").strip()
		if not raw_value:
			if raw_unit or raw_source or raw_region:
				raise ValueError(
					"CARBON_INTENSITY_UNIT, CARBON_INTENSITY_SOURCE, and "
					"CARBON_INTENSITY_REGION require CARBON_INTENSITY_VALUE."
				)
			return cls(
				value=None,
				unit=None,
				source=None,
				unavailable_reason="Carbon intensity is not configured.",
			)

		try:
			value = float(raw_value)
		except ValueError as error:
			raise ValueError("CARBON_INTENSITY_VALUE must be a finite non-negative number.") from error
		_validate_non_negative(value, "Carbon intensity")
		if raw_unit not in _INTENSITY_TO_GRAMS:
			raise ValueError(
				"CARBON_INTENSITY_UNIT must be gCO2e/kWh or kgCO2e/kWh."
			)
		return cls(
			value=value,
			unit=raw_unit,
			source=raw_source or "environment_configuration",
			region=raw_region or None,
		)


@dataclass(frozen=True)
class CarbonResult:
	"""Carbon result with explicit calculation and underlying-energy provenance."""

	carbon_scope: str
	carbon_gco2e: float | None
	carbon_status: CarbonStatus
	carbon_unit: str
	carbon_intensity_value: float | None
	carbon_intensity_unit: str | None
	carbon_intensity_gco2e_per_kwh: float | None
	carbon_intensity_source: str | None
	carbon_intensity_region: str | None
	calculation_method: str
	energy_value: float | None
	energy_unit: str
	energy_status: str
	energy_source: str
	energy_scope: str
	energy_method: str
	unavailable_reason: str | None = None

	def to_dict(self) -> dict[str, Any]:
		return asdict(self)


def calculate_carbon_emissions(
	energy_value: float | None,
	energy_unit: str,
	energy_status: str,
	energy_source: str,
	energy_scope: str,
	energy_method: str,
	intensity: CarbonIntensity,
	carbon_scope: str = "run_level",
) -> CarbonResult:
	"""Calculate gCO2e from energy and a configured intensity, preserving provenance."""
	if energy_unit not in {"Wh", "kWh"}:
		raise ValueError("Energy unit must be Wh or kWh.")
	if energy_status not in {"measured", "calculated", "estimated", "unavailable"}:
		raise ValueError("Energy status is invalid.")
	if energy_value is not None:
		_validate_non_negative(energy_value, "Energy")
	if energy_status == "unavailable" and energy_value is not None:
		raise ValueError("Unavailable energy cannot include an energy value.")
	if energy_status != "unavailable" and energy_value is None:
		raise ValueError("Available energy must include an energy value.")

	base = {
		"carbon_scope": carbon_scope,
		"carbon_unit": "gCO2e",
		"carbon_intensity_value": intensity.value,
		"carbon_intensity_unit": intensity.unit,
		"carbon_intensity_gco2e_per_kwh": intensity.value_gco2e_per_kwh,
		"carbon_intensity_source": intensity.source,
		"carbon_intensity_region": intensity.region,
		"calculation_method": (
			"energy_kWh * carbon_intensity_gCO2e_per_kWh"
		),
		"energy_value": float(energy_value) if energy_value is not None else None,
		"energy_unit": energy_unit,
		"energy_status": energy_status,
		"energy_source": energy_source,
		"energy_scope": energy_scope,
		"energy_method": energy_method,
	}
	if energy_value is None:
		reason = "Underlying energy is unavailable."
		if not intensity.available and intensity.unavailable_reason:
			reason = f"{reason} {intensity.unavailable_reason}"
		return CarbonResult(
			carbon_gco2e=None,
			carbon_status="unavailable",
			**base,
			unavailable_reason=reason,
		)
	if not intensity.available:
		return CarbonResult(
			carbon_gco2e=None,
			carbon_status="unavailable",
			**base,
			unavailable_reason=(
				intensity.unavailable_reason or "Carbon intensity is unavailable."
			),
		)

	energy_kwh = energy_value / 1000.0 if energy_unit == "Wh" else energy_value
	carbon_gco2e = energy_kwh * float(intensity.value_gco2e_per_kwh)
	if not math.isfinite(carbon_gco2e) or carbon_gco2e < 0:
		raise ValueError("Calculated carbon emissions must be finite and non-negative.")
	return CarbonResult(
		carbon_gco2e=carbon_gco2e,
		carbon_status="calculated",
		**base,
	)


def carbon_from_energy_record(
	record: Mapping[str, Any],
	intensity: CarbonIntensity,
	*,
	carbon_scope: str = "run_level",
) -> CarbonResult:
	"""Calculate carbon for an energy record using the project's canonical Wh unit."""
	return calculate_carbon_emissions(
		energy_value=record.get("energy_wh"),
		energy_unit="Wh",
		energy_status=str(record.get("energy_status", "unavailable")),
		energy_source=str(record.get("energy_source", "none")),
		energy_scope=str(record.get("energy_scope", "unavailable")),
		energy_method=str(record.get("energy_method", "unavailable")),
		intensity=intensity,
		carbon_scope=carbon_scope,
	)


def _validate_non_negative(value: object, label: str) -> None:
	if (
		isinstance(value, bool)
		or not isinstance(value, Real)
		or not math.isfinite(float(value))
		or value < 0
	):
		raise ValueError(f"{label} must be finite and non-negative.")
