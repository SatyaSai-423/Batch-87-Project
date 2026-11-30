"""Tests for the validated calibrated process-energy source."""

import json
from pathlib import Path
from types import SimpleNamespace
import time

import pytest

import automl.telemetry_components.calibrated_process_energy as source_module
from automl.telemetry_components.calibrated_energy import (
	FIT_FAMILIES,
	VALIDATION_FAMILIES,
	CalibrationObservation,
	make_calibration_record,
	save_calibration_record,
	validate_model,
)


_MACHINE_METADATA = {"cpu_model": "Test CPU"}


def _observation(
	family: str,
	repetition: int,
	cpu_seconds: float,
) -> CalibrationObservation:
	return CalibrationObservation(
		run_id=f"{family}-{repetition}",
		workload_family=family,
		repetition=repetition,
		process_cpu_seconds=cpu_seconds,
		wall_seconds=cpu_seconds + 1.0,
		package_energy_wh=72.0 * cpu_seconds / 3600.0 + 0.001,
		idle_energy_wh=0.001,
		idle_duration_seconds=cpu_seconds + 1.0,
		idle_energy_rate_wh_per_second=0.001 / (cpu_seconds + 1.0),
		expected_idle_energy_wh=0.001,
		adjusted_energy_wh=72.0 * cpu_seconds / 3600.0,
	)


def _save_valid_record(path: Path) -> None:
	fit = [
		_observation(family, repetition, 20.0 + repetition + family_index * 10)
		for family_index, family in enumerate(FIT_FAMILIES)
		for repetition in range(1, 11)
	]
	validation = [
		_observation(family, repetition, 25.0 + repetition)
		for family in VALIDATION_FAMILIES
		for repetition in range(1, 11)
	]
	metrics = validate_model(72.0, fit, validation, noise_floor_wh=1e-8)
	record = make_calibration_record(
		calibration_id="calibration-test-1",
		calibrated_at="2026-10-28T00:00:00+00:00",
		machine_metadata=_MACHINE_METADATA,
		fit_observations=fit,
		validation_observations=validation,
		beta_cpu_watts=72.0,
		validation_metrics=metrics,
		noise_floor_wh=1e-8,
		raw_study_reference="study-calibration-test-1.json",
	)
	save_calibration_record(path, record)


class _FakeProcess:
	def __init__(self, cpu_seconds: float = 100.0) -> None:
		self.cpu_seconds = cpu_seconds
		self.child_processes: list[object] = []
		self.child_error: Exception | None = None
		self.child_error_after_calls: int | None = None
		self.child_calls = 0

	def cpu_times(self):
		return SimpleNamespace(user=self.cpu_seconds, system=0.0)

	def children(self, *, recursive: bool):
		assert recursive is True
		self.child_calls += 1
		if (
			self.child_error_after_calls is not None
			and self.child_calls > self.child_error_after_calls
		):
			raise OSError("Child process enumeration failed")
		if self.child_error is not None:
			raise self.child_error
		return self.child_processes


@pytest.fixture
def install_process_fakes(monkeypatch: pytest.MonkeyPatch):
	process = _FakeProcess()
	monkeypatch.setattr(source_module.psutil, "Process", lambda: process)
	monkeypatch.setattr(
		source_module,
		"current_machine_metadata",
		lambda: _MACHINE_METADATA,
	)
	return process


def _make_source(
	path: Path,
	process: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> source_module.CalibratedProcessEnergySource:
	monkeypatch.setattr(source_module.psutil, "Process", lambda: process)
	monkeypatch.setattr(
		source_module,
		"current_machine_metadata",
		lambda: _MACHINE_METADATA,
	)
	return source_module.CalibratedProcessEnergySource(path)


def test_valid_persisted_calibration_loads_and_calculates_with_provenance(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	source = _make_source(path, process, monkeypatch)

	source.start()
	process.cpu_seconds += 30.0
	source.stop()
	result = source.result()

	assert result.energy_wh == pytest.approx(72.0 * 30.0 / 3600.0)
	assert result.energy_status == "estimated"
	assert result.energy_source == "calibrated_process_cpu"
	assert result.energy_scope == (
		"process-attributed CPU energy (calibrated estimate)"
	)
	for provenance in (
		"calibration-test-1",
		"cpu-seconds-zero-intercept-v1",
		"beta_cpu=72 W",
		"Test CPU",
		"CPU-time-based",
		"Wh per CPU-hour",
	):
		assert provenance in result.energy_method


def test_calibrated_checkpoints_use_sequential_cpu_time_deltas(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	source = _make_source(path, process, monkeypatch)
	source.start()

	process.cpu_seconds += 40.0
	interval_a = source.checkpoint()
	process.cpu_seconds += 45.0
	interval_b = source.checkpoint()
	process.cpu_seconds += 50.0
	source.stop()
	interval_c = source.result()

	assert interval_a.energy_wh == pytest.approx(72.0 * 40.0 / 3600.0)
	assert interval_b.energy_wh == pytest.approx(72.0 * 45.0 / 3600.0)
	assert interval_c.energy_wh == pytest.approx(72.0 * 50.0 / 3600.0)
	assert (
		interval_a.energy_wh + interval_b.energy_wh + interval_c.energy_wh
	) == pytest.approx(72.0 * 135.0 / 3600.0)
	assert all(
		result.energy_status == "estimated"
		for result in (interval_a, interval_b, interval_c)
	)


def test_missing_calibration_returns_unavailable(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	source = _make_source(tmp_path / "missing.json", install_process_fakes, monkeypatch)

	source.start()
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"
	assert source.unavailability_reason is not None
	assert "FileNotFoundError" in source.unavailability_reason


@pytest.mark.parametrize(
	"payload_change",
	[
		"corrupt",
		"invalid_encoding",
		"unaccepted",
		"negative_beta",
		"zero_beta",
		"nan_beta",
		"infinite_beta",
	],
)
def test_corrupt_or_unvalidated_calibration_returns_unavailable(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
	payload_change: str,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	if payload_change == "corrupt":
		path.write_text("{", encoding="utf-8")
	elif payload_change == "invalid_encoding":
		path.write_bytes(b"\xff")
	else:
		payload = json.loads(path.read_text(encoding="utf-8"))
		if payload_change == "unaccepted":
			payload["acceptance_result"] = False
		else:
			payload["beta_cpu_watts"] = {
				"negative_beta": -1.0,
				"zero_beta": 0.0,
				"nan_beta": float("nan"),
				"infinite_beta": float("inf"),
			}[payload_change]
		path.write_text(json.dumps(payload), encoding="utf-8")
	source = _make_source(path, install_process_fakes, monkeypatch)

	source.start()
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"
	assert source.unavailability_reason is not None
	if payload_change == "corrupt":
		assert "JSONDecodeError" in source.unavailability_reason
	elif payload_change == "invalid_encoding":
		assert "UnicodeDecodeError" in source.unavailability_reason


def test_unreadable_calibration_returns_unavailable(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	original_open = Path.open

	def deny_calibration_read(
		candidate_path: Path,
		*args: object,
		**kwargs: object,
	):
		if candidate_path == path:
			raise PermissionError("calibration access denied")
		return original_open(candidate_path, *args, **kwargs)

	monkeypatch.setattr(Path, "open", deny_calibration_read)
	source = _make_source(path, install_process_fakes, monkeypatch)

	source.start()
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"
	assert source.unavailability_reason is not None
	assert "PermissionError" in source.unavailability_reason
	assert "calibration access denied" in source.unavailability_reason


@pytest.mark.parametrize(
	"cpu_delta",
	[
		0.0,
		20.0,
		61.0,
	],
	ids=["zero-below-range", "below-range", "above-range"],
)
def test_cpu_time_outside_validated_range_returns_unavailable(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
	cpu_delta: float,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	source = _make_source(path, process, monkeypatch)

	source.start()
	process.cpu_seconds += cpu_delta
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"


@pytest.mark.parametrize(
	"cpu_delta",
	[float("nan"), float("inf"), -1.0],
	ids=["nan", "infinity", "negative"],
)
def test_nonfinite_or_negative_cpu_time_delta_returns_unavailable(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
	cpu_delta: float,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	source = _make_source(path, process, monkeypatch)

	source.start()
	process.cpu_seconds += cpu_delta
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"


def test_child_process_or_child_monitor_failure_fails_closed(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	process.child_processes.append(object())
	source = _make_source(path, process, monkeypatch)

	source.start()
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"


def test_child_process_detected_between_checkpoints_invalidates_interval(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	source = _make_source(path, process, monkeypatch)
	source.start()
	process.child_processes.append(object())
	deadline = time.monotonic() + 1.0
	while not source._child_detected and time.monotonic() < deadline:
		time.sleep(0.005)

	process.cpu_seconds += 40.0
	interval = source.checkpoint()
	source.stop()

	assert source._child_detected
	assert interval.energy_wh is None
	assert interval.energy_status == "unavailable"
	assert source.result().energy_status == "unavailable"


def test_child_monitor_error_fails_closed(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	process.child_error_after_calls = 1
	source = _make_source(path, process, monkeypatch)

	source.start()
	thread = source._monitor
	assert thread is not None
	thread.join(timeout=1.0)
	source.stop()

	assert process.child_calls >= 2
	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"


def test_machine_mismatch_fails_closed(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	monkeypatch.setattr(
		source_module,
		"current_machine_metadata",
		lambda: {"cpu_model": "Different CPU"},
	)
	source = source_module.CalibratedProcessEnergySource(path)

	source.start()
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"


def test_explicit_calibration_path_and_repeated_lifecycle_are_safe(
	tmp_path: Path,
	install_process_fakes: _FakeProcess,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "active.json"
	_save_valid_record(path)
	process = install_process_fakes
	source = _make_source(path, process, monkeypatch)

	source.start()
	source.start()
	process.cpu_seconds += 30.0
	source.stop()
	result = source.result()
	source.stop()

	assert source.result() == result
	assert result.energy_status == "estimated"
