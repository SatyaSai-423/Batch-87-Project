"""Tests for configured-factor carbon-equivalent calculations."""

import pytest
import pandas as pd

from automl.carbon import (
	CarbonIntensity,
	calculate_carbon_emissions,
	carbon_from_energy_record,
)
from automl.telemetry import RunTelemetry
import automl.trainer as trainer_module
from automl.trainer import AutoMLTrainer


@pytest.fixture(autouse=True)
def _unset_carbon_configuration(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	for name in (
		"CARBON_INTENSITY_VALUE",
		"CARBON_INTENSITY_UNIT",
		"CARBON_INTENSITY_SOURCE",
		"CARBON_INTENSITY_REGION",
	):
		monkeypatch.delenv(name, raising=False)


def _intensity(
	value: float = 400.0,
	unit: str = "gCO2e/kWh",
) -> CarbonIntensity:
	return CarbonIntensity(
		value=value,
		unit=unit,
		source="test-config",
		region="test-region",
	)


def _calculate(
	energy_value: float | None,
	energy_unit: str = "Wh",
	energy_status: str = "measured",
	intensity: CarbonIntensity | None = None,
):
	return calculate_carbon_emissions(
		energy_value=energy_value,
		energy_unit=energy_unit,
		energy_status=energy_status,
		energy_source="test_energy",
		energy_scope="test energy scope",
		energy_method="test energy method",
		intensity=intensity or _intensity(),
	)


def test_wh_is_converted_to_kwh_before_carbon_calculation() -> None:
	result = _calculate(0.5)

	assert result.carbon_gco2e == pytest.approx(0.2)
	assert result.energy_unit == "Wh"
	assert result.carbon_unit == "gCO2e"
	assert result.calculation_method == "energy_kWh * carbon_intensity_gCO2e_per_kWh"


def test_kwh_and_kg_intensity_units_are_converted_safely() -> None:
	result = _calculate(
		2.0,
		energy_unit="kWh",
		intensity=_intensity(0.4, "kgCO2e/kWh"),
	)

	assert result.carbon_gco2e == pytest.approx(800.0)
	assert result.carbon_intensity_gco2e_per_kwh == pytest.approx(400.0)


def test_zero_energy_is_zero_carbon() -> None:
	result = _calculate(0.0)

	assert result.carbon_gco2e == 0.0
	assert result.carbon_status == "calculated"


def test_unavailable_energy_has_null_carbon() -> None:
	result = _calculate(None, energy_status="unavailable")

	assert result.carbon_gco2e is None
	assert result.carbon_status == "unavailable"
	assert result.unavailable_reason == "Underlying energy is unavailable."


def test_unavailable_intensity_has_null_carbon_and_reason() -> None:
	intensity = CarbonIntensity(
		value=None,
		unit=None,
		source=None,
		unavailable_reason="Carbon intensity is not configured.",
	)

	result = _calculate(1.0, intensity=intensity)

	assert result.carbon_gco2e is None
	assert result.carbon_status == "unavailable"
	assert result.unavailable_reason == "Carbon intensity is not configured."
	assert result.energy_value == 1.0


@pytest.mark.parametrize("energy", [-0.1, float("nan"), float("inf"), float("-inf")])
def test_negative_or_non_finite_energy_is_rejected(energy: float) -> None:
	with pytest.raises(ValueError, match="Energy must be finite and non-negative"):
		_calculate(energy)


@pytest.mark.parametrize("factor", [-1.0, float("nan"), float("inf"), float("-inf")])
def test_negative_or_non_finite_carbon_intensity_is_rejected(factor: float) -> None:
	with pytest.raises(ValueError, match="Carbon intensity must be finite and non-negative"):
		_intensity(factor)


def test_environment_requires_explicit_units_and_does_not_invent_factor(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	for name in (
		"CARBON_INTENSITY_VALUE",
		"CARBON_INTENSITY_UNIT",
		"CARBON_INTENSITY_SOURCE",
		"CARBON_INTENSITY_REGION",
	):
		monkeypatch.delenv(name, raising=False)

	assert CarbonIntensity.from_environment().available is False
	monkeypatch.setenv("CARBON_INTENSITY_VALUE", "400")
	with pytest.raises(ValueError, match="CARBON_INTENSITY_UNIT"):
		CarbonIntensity.from_environment()


@pytest.mark.parametrize(
	("status", "source"),
	[
		("measured", "windows_emi_v2"),
		("estimated", "calibrated_process_cpu"),
	],
)
def test_energy_provenance_is_preserved(
	status: str,
	source: str,
) -> None:
	result = calculate_carbon_emissions(
		energy_value=0.25,
		energy_unit="Wh",
		energy_status=status,
		energy_source=source,
		energy_scope="package scope" if status == "measured" else "process scope",
		energy_method="source-specific method",
		intensity=_intensity(),
	)

	assert result.energy_status == status
	assert result.energy_source == source
	assert result.energy_scope in {"package scope", "process scope"}
	assert result.energy_method == "source-specific method"
	assert result.carbon_intensity_source == "test-config"


def test_candidate_carbon_has_its_own_scope() -> None:
	result = carbon_from_energy_record(
		{
			"energy_wh": 0.25,
			"energy_status": "measured",
			"energy_source": "windows_emi_v2",
			"energy_scope": "candidate stage",
			"energy_method": "stage measurement",
		},
		_intensity(),
		carbon_scope="candidate_fidelity_stage",
	)

	assert result.carbon_scope == "candidate_fidelity_stage"
	assert result.carbon_gco2e == pytest.approx(0.1)


def test_trainer_result_contains_scoped_carbon_and_candidate_provenance(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setenv("CARBON_INTENSITY_VALUE", "400")
	monkeypatch.setenv("CARBON_INTENSITY_UNIT", "gCO2e/kWh")
	monkeypatch.setenv("CARBON_INTENSITY_SOURCE", "test-grid-factor")

	class _Collector:
		def start(self) -> None:
			pass

		def stop(self) -> RunTelemetry:
			return RunTelemetry(
				energy_wh=0.5,
				energy_status="estimated",
				energy_source="calibrated_process_cpu",
				energy_scope="calibrated process scope",
				energy_method="calibrated CPU estimate",
			)

	def workflow(*args, **kwargs):
		return {
			"task_type": "classification",
			"requested_task_type": "auto",
			"resolved_task_type": "classification",
			"flaml_energy": {
				"energy_wh": 0.25,
				"energy_status": "measured",
				"energy_source": "windows_emi_v2",
				"energy_scope": "FLAML package scope",
				"energy_method": "FLAML boundary measurement",
			},
			"optuna_trials": [
				{
					"stage_history": [
						{
							"energy_wh": 0.1,
							"energy_status": "measured",
							"energy_source": "windows_emi_v2",
							"energy_scope": "candidate stage",
							"energy_method": "candidate stage measurement",
						},
						{
							"energy_wh": None,
							"energy_status": "unavailable",
						},
					]
				}
			],
			"pareto_selected_energy_wh": 0.1,
			"pareto_selected_energy_status": "measured",
			"pareto_selected_energy_source": "windows_emi_v2",
			"pareto_selected_energy_scope": "candidate stage",
			"pareto_selected_energy_method": "candidate stage measurement",
		}

	trainer = AutoMLTrainer(
		pd.DataFrame({"feature": [0, 1], "target": [0, 1]}),
		target_column="target",
	)
	monkeypatch.setattr(trainer_module, "RunTelemetryCollector", _Collector)
	monkeypatch.setattr(trainer, "_train_workflow", workflow)

	result = trainer.train()

	assert result["carbon"]["run_level"]["carbon_gco2e"] == pytest.approx(0.2)
	assert result["carbon"]["run_level"]["energy_status"] == "estimated"
	assert result["carbon"]["flaml_aggregate_search"]["carbon_gco2e"] == pytest.approx(0.1)
	assert result["carbon"]["flaml_aggregate_search"]["energy_status"] == "measured"
	assert result["carbon"]["selected_candidate"]["carbon_gco2e"] == pytest.approx(0.04)
	stage_history = result["optuna_trials"][0]["stage_history"]
	assert stage_history[0]["carbon"]["carbon_gco2e"] == pytest.approx(0.04)
	assert "carbon" not in stage_history[1]
	assert result["resource_telemetry"].carbon_gco2e == pytest.approx(0.2)
	assert result["resource_telemetry"].carbon_underlying_energy_source == (
		"calibrated_process_cpu"
	)


def test_trainer_does_not_create_candidate_carbon_without_energy() -> None:
	trainer = AutoMLTrainer(
		pd.DataFrame({"feature": [0, 1], "target": [0, 1]}),
		target_column="target",
	)
	result = {
		"flaml_energy": {
			"energy_wh": None,
			"energy_status": "unavailable",
		},
		"optuna_trials": [
			{"stage_history": [{"energy_wh": None, "energy_status": "unavailable"}]}
		],
	}

	trainer._attach_carbon_results(result)

	assert "selected_candidate" not in result["carbon"]
	assert "carbon" not in result["optuna_trials"][0]["stage_history"][0]


def test_carbon_configuration_error_is_explicit(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setenv("CARBON_INTENSITY_VALUE", "-5")
	monkeypatch.setenv("CARBON_INTENSITY_UNIT", "gCO2e/kWh")
	with pytest.raises(ValueError, match="Carbon intensity must be finite"):
		AutoMLTrainer(
			pd.DataFrame({"feature": [0, 1], "target": [0, 1]}),
			target_column="target",
		)
