"""Tests for offline calibrated CPU-energy study logic."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace
import threading
import time

import pytest

import scripts.calibrate_process_energy as calibration_runner
from scripts.calibrate_process_energy import _measure_interval
from automl.telemetry_components.calibrated_energy import (
	CALIBRATION_METHOD,
	CALIBRATION_SCOPE,
	ESTIMATOR_VERSION,
	FIT_FAMILIES,
	SCHEMA_VERSION,
	VALIDATION_FAMILIES,
	WORKLOAD_FAMILY_SPLIT,
	CalibrationDataError,
	CalibrationObservation,
	adjusted_energy_wh,
	counter_delta_wh,
	deterministic_family_split,
	empirical_noise_floor_wh,
	fit_beta_cpu,
	load_calibration_record,
	make_calibration_record,
	make_observation,
	predict_energy_wh,
	save_calibration_record,
	validate_model,
	validate_record_payload,
)


def _observation(
	family: str,
	repetition: int,
	cpu_seconds: float,
	energy_wh: float,
	*,
	exclusion_reason: str | None = None,
) -> CalibrationObservation:
	return CalibrationObservation(
		run_id=f"{family}-{repetition}",
		workload_family=family,
		repetition=repetition,
		process_cpu_seconds=cpu_seconds,
		wall_seconds=cpu_seconds + 1.0,
		package_energy_wh=energy_wh + 0.001,
		idle_energy_wh=0.001,
		idle_duration_seconds=cpu_seconds + 1.0,
		idle_energy_rate_wh_per_second=0.001 / (cpu_seconds + 1.0),
		expected_idle_energy_wh=0.001,
		adjusted_energy_wh=energy_wh if exclusion_reason is None else None,
		exclusion_reason=exclusion_reason,
	)


def _study_observations(
	beta: float = 72.0,
) -> tuple[list[CalibrationObservation], list[CalibrationObservation]]:
	fit = [
		_observation(
			family,
			repetition,
			cpu_seconds=float(20 + repetition + family_index * 10),
			energy_wh=beta * (20 + repetition + family_index * 10) / 3600,
		)
		for family_index, family in enumerate(FIT_FAMILIES)
		for repetition in range(1, 11)
	]
	validation = [
		_observation(
			family,
			repetition,
			cpu_seconds=float(25 + repetition),
			energy_wh=beta * (25 + repetition) / 3600,
		)
		for family in VALIDATION_FAMILIES
		for repetition in range(1, 11)
	]
	return fit, validation


def test_beta_fit_recovers_zero_intercept_coefficient_and_units() -> None:
	fit, _ = _study_observations(beta=90.0)

	assert fit_beta_cpu(fit) == pytest.approx(90.0)
	assert predict_energy_wh(90.0, 3600.0) == pytest.approx(90.0)
	assert predict_energy_wh(90.0, 0.0) == 0.0


@pytest.mark.parametrize(
	"beta",
	[None, float("nan"), float("inf"), -1.0, 0.0],
	ids=["missing", "nan", "infinity", "negative", "zero"],
)
def test_invalid_or_nonpositive_coefficients_are_rejected(beta: object) -> None:
	with pytest.raises(CalibrationDataError):
		predict_energy_wh(beta, 1.0)


def test_fit_rejects_empty_data_instead_of_using_a_default_coefficient() -> None:
	with pytest.raises(CalibrationDataError, match="No valid calibration observations"):
		fit_beta_cpu([])


def test_baseline_subtraction_scales_idle_rate_to_workload_duration() -> None:
	adjusted = adjusted_energy_wh(
		package_energy_wh=0.08,
		idle_energy_wh=0.01,
		idle_duration_seconds=10.0,
		workload_duration_seconds=20.0,
		noise_floor_wh=0.001,
	)

	assert adjusted == pytest.approx(0.06)


def test_negative_or_below_floor_adjusted_energy_is_rejected() -> None:
	with pytest.raises(CalibrationDataError, match="at or below"):
		adjusted_energy_wh(0.01, 0.02, 10.0, 10.0, 0.001)
	with pytest.raises(CalibrationDataError, match="at or below"):
		adjusted_energy_wh(0.0205, 0.02, 10.0, 10.0, 0.001)


def test_invalid_emi_counter_delta_is_rejected() -> None:
	assert counter_delta_wh(1_000_000_000_000, 2_500_000_000_000) == pytest.approx(1.5)
	with pytest.raises(CalibrationDataError, match="decreased"):
		counter_delta_wh(20, 19)
	with pytest.raises(CalibrationDataError, match="non-negative integers"):
		counter_delta_wh(-1, 10)


def test_observation_rejects_child_process_and_invalid_measurements() -> None:
	child_observation = make_observation(
		run_id="child",
		workload_family=FIT_FAMILIES[0],
		repetition=1,
		process_cpu_seconds=10.0,
		wall_seconds=10.0,
		package_energy_wh=0.1,
		idle_energy_wh=0.01,
		idle_duration_seconds=10.0,
		noise_floor_wh=0.001,
		child_process_detected=True,
	)
	missing_emi = make_observation(
		run_id="missing",
		workload_family=FIT_FAMILIES[0],
		repetition=2,
		process_cpu_seconds=10.0,
		wall_seconds=10.0,
		package_energy_wh=None,
		idle_energy_wh=0.01,
		idle_duration_seconds=10.0,
		noise_floor_wh=0.001,
	)

	assert not child_observation.is_valid
	assert "child process" in child_observation.exclusion_reason.lower()
	assert not missing_emi.is_valid
	assert "package energy" in missing_emi.exclusion_reason.lower()


def test_noise_floor_uses_paired_idle_rate_difference() -> None:
	rates = [0.001, 0.001] * 9 + [0.001, 0.0011]

	assert empirical_noise_floor_wh(rates, 10.0) == pytest.approx(0.00055)


def test_workload_child_process_detection_invalidates_observation() -> None:
	class FakeReader:
		value = 1_000_000_000_000

		def read_energy_pwh(self) -> int:
			self.value += 1_000_000_000
			return self.value

	class FakeProcess:
		def cpu_times(self):
			return SimpleNamespace(user=1.0, system=0.5)

		def children(self, recursive: bool = True):
			return [object()]

	detected = threading.Event()
	measurement = _measure_interval(
		FakeReader(),
		FakeProcess(),
		0.02,
		workload=lambda deadline: _burn_until_deadline(deadline),
		child_process_detected=detected,
	)
	observation = make_observation(
		run_id="child-detected",
		workload_family=FIT_FAMILIES[0],
		repetition=1,
		process_cpu_seconds=measurement.process_cpu_seconds,
		wall_seconds=measurement.wall_seconds,
		package_energy_wh=measurement.package_energy_wh,
		idle_energy_wh=0.0,
		idle_duration_seconds=1.0,
		noise_floor_wh=0.0,
		child_process_detected=detected.is_set(),
	)

	assert detected.is_set()
	assert not observation.is_valid
	assert "child process" in observation.exclusion_reason.lower()


def _burn_until_deadline(deadline: float) -> None:
	while time.monotonic() < deadline:
		pass


def test_family_split_is_deterministic_and_keeps_families_whole() -> None:
	families = list(reversed((*FIT_FAMILIES, *VALIDATION_FAMILIES)))

	split = deterministic_family_split(families)

	assert split == WORKLOAD_FAMILY_SPLIT
	assert not set(split["fit"]).intersection(split["validation"])
	with pytest.raises(CalibrationDataError, match="exactly match"):
		deterministic_family_split(families[:-1])


def test_validation_reports_metrics_and_accepts_registered_synthetic_case() -> None:
	fit, validation = _study_observations(beta=72.0)
	metrics = validate_model(72.0, fit, validation, noise_floor_wh=1e-7)

	assert metrics["mae_wh"] == pytest.approx(0.0)
	assert metrics["rmse_wh"] == pytest.approx(0.0)
	assert metrics["normalized_mae"] == pytest.approx(0.0)
	assert metrics["median_absolute_percentage_error"] == pytest.approx(0.0)
	assert metrics["p90_absolute_percentage_error"] == pytest.approx(0.0)
	assert metrics["r2"] == pytest.approx(1.0)
	assert metrics["accepted"] is True
	assert all(metrics["criteria"].values())


def test_validation_rejects_poor_fit_and_out_of_range_cpu_time() -> None:
	fit, validation = _study_observations(beta=72.0)
	poor_fit = validate_model(120.0, fit, validation, noise_floor_wh=1e-7)
	out_of_range_observations = [
		_observation(item.workload_family, item.repetition, 1000.0, item.adjusted_energy_wh)
		for item in validation
	]
	out_of_range = validate_model(
		72.0,
		fit,
		out_of_range_observations,
		noise_floor_wh=1e-7,
	)

	assert poor_fit["accepted"] is False
	assert poor_fit["criteria"]["normalized_mae_at_most_20_percent"] is False
	assert out_of_range["accepted"] is False
	assert out_of_range["criteria"]["validation_cpu_time_within_fit_range"] is False


def test_family_bias_is_part_of_validation_acceptance() -> None:
	fit, validation = _study_observations(beta=72.0)
	biased_validation = [
		_observation(
			item.workload_family,
			item.repetition,
			item.process_cpu_seconds,
			item.adjusted_energy_wh * (1.5 if item.workload_family == VALIDATION_FAMILIES[0] else 1.0),
		)
		for item in validation
	]
	metrics = validate_model(72.0, fit, biased_validation, noise_floor_wh=1e-7)

	assert metrics["criteria"]["no_family_bias_over_20_percent"] is False
	assert metrics["accepted"] is False


def test_failed_validation_cannot_persist_active_record(tmp_path) -> None:
	fit, validation = _study_observations()
	metrics = validate_model(200.0, fit, validation, noise_floor_wh=1e-7)
	active_path = tmp_path / "active.json"
	valid_metrics = validate_model(72.0, fit, validation, noise_floor_wh=1e-7)
	record = make_calibration_record(
		calibration_id="failed-study",
		calibrated_at="2026-10-28T00:00:00+00:00",
		machine_metadata={"cpu_model": "test"},
		fit_observations=fit,
		validation_observations=validation,
		beta_cpu_watts=72.0,
		validation_metrics=valid_metrics,
		noise_floor_wh=1e-7,
		raw_study_reference="study.json",
	)

	with pytest.raises(CalibrationDataError):
		save_calibration_record(
			active_path,
			replace(record, beta_cpu_watts=200.0, validation_metrics=metrics),
		)
	assert not active_path.exists()


@pytest.mark.parametrize("valid_measurements", [False, True])
def test_runner_persists_only_successfully_validated_study(
	tmp_path,
	monkeypatch: pytest.MonkeyPatch,
	valid_measurements: bool,
) -> None:
	class FakeReader:
		source = "fake_emi"
		scope = "fake package counter"

		def open(self) -> None:
			pass

		def close(self) -> None:
			pass

	class FakeProcess:
		pass

	monkeypatch.setattr(
		calibration_runner,
		"sys",
		SimpleNamespace(platform="win32"),
	)
	monkeypatch.setattr(
		calibration_runner,
		"machine_metadata",
		lambda: {"cpu_model": "Test CPU", "logical_cpu_count": 8},
	)
	monkeypatch.setattr(
		calibration_runner.psutil,
		"Process",
		lambda: FakeProcess(),
	)

	def fake_interval(reader, process, duration, *, workload=None, **kwargs):
		idle_energy = 0.01
		cpu_seconds = 0.0 if workload is None else 10.0
		added_energy = (
			72.0 * cpu_seconds / 3600.0 if valid_measurements else 0.0
		)
		return calibration_runner.IntervalMeasurement(
			wall_seconds=duration,
			process_cpu_seconds=cpu_seconds,
			package_energy_wh=idle_energy + added_energy,
		)

	monkeypatch.setattr(calibration_runner, "_measure_interval", fake_interval)

	result = calibration_runner.run_calibration(
		duration_seconds=5.0,
		output_directory=tmp_path,
		reader=FakeReader(),
		process=FakeProcess(),
	)

	active_path = tmp_path / "active.json"
	study_path = tmp_path / f"study-{result['calibration_id']}.json"
	assert study_path.is_file()
	if valid_measurements:
		assert result["acceptance_result"] is True
		assert active_path.is_file()
		assert result["active_record_reference"] == "active.json"
		assert load_calibration_record(active_path).beta_cpu_watts == pytest.approx(72.0)
	else:
		assert result["acceptance_result"] is False
		assert result["active_record_reference"] is None
		assert not active_path.exists()


def test_valid_calibration_record_persists_atomically_and_reloads(tmp_path) -> None:
	fit, validation = _study_observations()
	metrics = validate_model(72.0, fit, validation, noise_floor_wh=1e-7)
	record = make_calibration_record(
		calibration_id="valid-study",
		calibrated_at="2026-10-28T00:00:00+00:00",
		machine_metadata={"cpu_model": "Test CPU", "logical_cpu_count": 8},
		fit_observations=fit,
		validation_observations=validation,
		beta_cpu_watts=72.0,
		validation_metrics=metrics,
		noise_floor_wh=1e-7,
		raw_study_reference="study-valid-study.json",
	)
	active_path = tmp_path / "active.json"

	save_calibration_record(active_path, record)
	loaded = load_calibration_record(
		active_path,
		expected_machine_metadata=record.machine_metadata,
	)

	assert loaded == record
	assert json.loads(active_path.read_text(encoding="utf-8"))["acceptance_result"] is True
	assert not list(tmp_path.glob("*.tmp"))
	assert record.schema_version == SCHEMA_VERSION
	assert record.estimator_version == ESTIMATOR_VERSION
	assert record.energy_status == "estimated"
	assert record.energy_source == "calibrated_process_cpu"
	assert record.calibration_scope == CALIBRATION_SCOPE
	assert record.calibration_methodology == CALIBRATION_METHOD


@pytest.mark.parametrize(
	"mutator",
	[
		lambda payload: payload.update(beta_cpu_watts=float("nan")),
		lambda payload: payload.update(beta_cpu_watts=-1.0),
		lambda payload: payload.update(acceptance_result=False),
		lambda payload: payload.update(estimator_version="unknown"),
		lambda payload: payload.update(calibration_scope="whole laptop"),
	],
)
def test_malformed_or_unaccepted_record_payload_is_rejected(mutator) -> None:
	fit, validation = _study_observations()
	metrics = validate_model(72.0, fit, validation, noise_floor_wh=1e-7)
	record = make_calibration_record(
		calibration_id="valid-study",
		calibrated_at="2026-10-28T00:00:00+00:00",
		machine_metadata={"cpu_model": "Test CPU"},
		fit_observations=fit,
		validation_observations=validation,
		beta_cpu_watts=72.0,
		validation_metrics=metrics,
		noise_floor_wh=1e-7,
		raw_study_reference="study.json",
	)
	payload = record.to_dict()
	mutator(payload)

	with pytest.raises(CalibrationDataError):
		validate_record_payload(payload)


def test_corrupt_json_record_is_rejected(tmp_path) -> None:
	path = tmp_path / "active.json"
	path.write_text("{", encoding="utf-8")

	with pytest.raises(CalibrationDataError, match="could not be read"):
		load_calibration_record(path)


def test_record_is_bound_to_matching_machine_metadata(tmp_path) -> None:
	fit, validation = _study_observations()
	metrics = validate_model(72.0, fit, validation, noise_floor_wh=1e-7)
	record = make_calibration_record(
		calibration_id="machine-bound",
		calibrated_at="2026-10-28T00:00:00+00:00",
		machine_metadata={"cpu_model": "Test CPU"},
		fit_observations=fit,
		validation_observations=validation,
		beta_cpu_watts=72.0,
		validation_metrics=metrics,
		noise_floor_wh=1e-7,
		raw_study_reference="study.json",
	)
	path = tmp_path / "active.json"
	save_calibration_record(path, record)

	with pytest.raises(CalibrationDataError, match="different machine"):
		load_calibration_record(path, {"cpu_model": "Other CPU"})


def test_observation_above_noise_floor_is_not_clamped_or_fabricated() -> None:
	observation = make_observation(
		run_id="observed",
		workload_family=FIT_FAMILIES[0],
		repetition=1,
		process_cpu_seconds=20.0,
		wall_seconds=20.0,
		package_energy_wh=0.02,
		idle_energy_wh=0.01,
		idle_duration_seconds=20.0,
		noise_floor_wh=1e-6,
	)

	assert observation.is_valid
	assert observation.adjusted_energy_wh == pytest.approx(0.01)
	assert math.isfinite(observation.adjusted_energy_wh)
