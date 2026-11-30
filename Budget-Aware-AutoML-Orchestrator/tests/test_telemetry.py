"""Tests for best-effort run-level resource telemetry."""

import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

import automl.telemetry_components.codecarbon_energy as codecarbon_energy_module
import automl.telemetry_components.energy as energy_module
import automl.telemetry_components.process as process_module
import automl.trainer as trainer_module
from automl.database import Experiment
from automl.telemetry import RunTelemetryCollector, WindowsEmiEnergySource
from automl.trainer import AutoMLTrainer


def _v2_metadata(
	channels: list[tuple[str, int]],
	oem: str = "Microsoft",
	model: str = "PPM",
) -> bytes:
	def fixed_wide_string(value: str) -> bytes:
		encoded = value.encode("utf-16-le")
		assert len(encoded) <= 32
		return encoded + bytes(32 - len(encoded))

	metadata = bytearray(fixed_wide_string(oem) + fixed_wide_string(model))
	metadata.extend((1).to_bytes(2, "little"))
	metadata.extend(len(channels).to_bytes(2, "little"))
	for channel_name, unit in channels:
		encoded_name = (channel_name + "\x00").encode("utf-16-le")
		metadata.extend(unit.to_bytes(4, "little"))
		metadata.extend(len(encoded_name).to_bytes(2, "little"))
		metadata.extend(encoded_name)
	return bytes(metadata)


def _v2_reader(
	channels: list[tuple[str, int]],
	measurements: list[list[int]],
) -> energy_module._WindowsEmiCounterReader:
	reader = energy_module._WindowsEmiCounterReader()
	reader._handle = 1

	class FakeKernel:
		def CloseHandle(self, handle: int) -> int:
			return 1

	reader._kernel32 = FakeKernel()
	metadata = _v2_metadata(channels)
	measurement_iter = iter(measurements)

	def device_io_control(code: int, output_size: int) -> bytes:
		if code == energy_module._EMI_IOCTL_VERSION:
			return (2).to_bytes(2, "little")
		if code == energy_module._EMI_IOCTL_METADATA_SIZE:
			return len(metadata).to_bytes(4, "little")
		if code == energy_module._EMI_IOCTL_METADATA:
			return metadata
		if code == energy_module._EMI_IOCTL_MEASUREMENT:
			values = next(measurement_iter)
			return b"".join(
				value.to_bytes(8, "little") + (index + 1).to_bytes(8, "little")
				for index, value in enumerate(values)
			)
		raise AssertionError(f"Unexpected EMI IOCTL: {code:#x}")

	reader._device_io_control = device_io_control
	reader._validate_metadata()
	return reader


def test_collector_measures_run_and_stops_safely(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "linux")
	collector = RunTelemetryCollector()

	collector.start()
	snapshot = collector.snapshot()
	result = collector.stop()

	assert snapshot.wall_time_seconds is not None
	assert snapshot.wall_time_seconds >= 0
	assert result.wall_time_seconds is not None
	assert result.wall_time_seconds >= 0
	if result.cpu_time_status != "unavailable":
		assert result.cpu_time_seconds is not None
		assert result.cpu_time_seconds >= 0
	if result.peak_memory_status != "unavailable":
		assert result.peak_memory_mb is not None
		assert result.peak_memory_mb > 0
		assert result.memory_sample_count >= 1
	if result.cpu_utilization_status != "unavailable":
		assert result.cpu_utilization_percent is not None
		assert result.cpu_utilization_percent >= 0
	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.carbon_gco2e is None
	assert result.carbon_status == "unavailable"
	assert collector.stop() == result


def test_unavailable_process_metrics_are_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "linux")

	class UnavailableProcess:
		def memory_info(self):
			raise OSError("RSS unavailable")

		def cpu_times(self):
			raise OSError("CPU time unavailable")

	monkeypatch.setattr(
		"automl.telemetry_components.process.psutil.Process",
		lambda: UnavailableProcess(),
	)
	collector = RunTelemetryCollector()

	collector.start()
	result = collector.stop()

	assert result.wall_time_status == "measured"
	assert result.wall_time_seconds is not None
	assert result.wall_time_seconds >= 0
	assert result.cpu_time_seconds is None
	assert result.cpu_time_status == "unavailable"
	assert result.peak_memory_mb is None
	assert result.peak_memory_status == "unavailable"
	assert result.cpu_utilization_percent is None
	assert result.cpu_utilization_status == "unavailable"
	assert result.energy_status == "unavailable"
	assert result.carbon_status == "unavailable"


def test_process_access_failure_returns_unavailable_metrics(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "linux")
	monkeypatch.setattr(
		"automl.telemetry_components.process.psutil.Process",
		lambda: (_ for _ in ()).throw(OSError("process unavailable")),
	)
	collector = RunTelemetryCollector()

	collector.start()
	result = collector.stop()

	assert result.wall_time_status == "measured"
	assert result.cpu_time_status == "unavailable"
	assert result.peak_memory_status == "unavailable"
	assert result.cpu_utilization_status == "unavailable"
	assert result.energy_status == "unavailable"
	assert result.carbon_status == "unavailable"


class _FakeEnergyCounter:
	source = "fake_emi"
	scope = "test CPU package counter; not process-level"

	def __init__(self, readings: list[object]) -> None:
		self.readings = iter(readings)
		self.closed = False

	def open(self) -> None:
		pass

	def read_energy_pwh(self) -> int:
		value = next(self.readings)
		if isinstance(value, Exception):
			raise value
		return value

	def close(self) -> None:
		self.closed = True


class _FakeEnergySource:
	def __init__(
		self,
		result: object,
		*,
		start_error: Exception | None = None,
		stop_error: Exception | None = None,
		result_error: Exception | None = None,
	) -> None:
		self._result = result
		self._start_error = start_error
		self._stop_error = stop_error
		self._result_error = result_error
		self.start_count = 0
		self.stop_count = 0
		self.result_count = 0

	def start(self) -> None:
		self.start_count += 1
		if self._start_error is not None:
			raise self._start_error

	def stop(self) -> None:
		self.stop_count += 1
		if self._stop_error is not None:
			raise self._stop_error

	def result(self):
		self.result_count += 1
		if self._result_error is not None:
			raise self._result_error
		return self._result


class _FakeCheckpointEnergySource(_FakeEnergySource):
	def __init__(
		self,
		interval_results: list[energy_module.RunTelemetry],
		final_result: energy_module.RunTelemetry,
	) -> None:
		super().__init__(final_result)
		self._interval_results = iter(interval_results)
		self.checkpoint_count = 0

	def checkpoint(self) -> energy_module.RunTelemetry:
		self.checkpoint_count += 1
		return next(self._interval_results)


def _default_energy_collector(
	monkeypatch: pytest.MonkeyPatch,
	emi_source: _FakeEnergySource,
	calibrated_source: _FakeEnergySource,
) -> RunTelemetryCollector:
	monkeypatch.setattr(
		process_module, "WindowsEmiEnergySource", lambda: emi_source
	)
	monkeypatch.setattr(
		process_module, "CalibratedProcessEnergySource", lambda: calibrated_source
	)
	collector = RunTelemetryCollector()
	assert collector._energy_sources == (emi_source, calibrated_source)
	return collector


def _valid_energy_result(
	energy_wh: float,
	source: str,
	status: str = "estimated",
) -> energy_module.RunTelemetry:
	return energy_module.RunTelemetry(
		energy_wh=energy_wh,
		energy_status=status,
		energy_source=source,
		energy_scope=f"{source} scope",
		energy_method=f"{source} method",
	)


def test_default_energy_source_types_are_emi_then_calibrated_cpu() -> None:
	collector = RunTelemetryCollector()

	assert isinstance(collector._energy_sources[0], energy_module.WindowsEmiEnergySource)
	assert isinstance(
		collector._energy_sources[1],
		process_module.CalibratedProcessEnergySource,
	)
	assert len(collector._energy_sources) == 2
	assert not any(
		isinstance(source, codecarbon_energy_module.CodeCarbonEnergySource)
		for source in collector._energy_sources
	)


def test_default_energy_sources_are_emi_then_calibrated_cpu(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	emi_source = _FakeEnergySource(
		_valid_energy_result(2.0, "windows_emi", status="measured")
	)
	calibrated_source = _FakeEnergySource(
		_valid_energy_result(8.0, "calibrated_process_cpu")
	)
	collector = _default_energy_collector(monkeypatch, emi_source, calibrated_source)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 2.0
	assert result.energy_source == "windows_emi"
	assert result.energy_status == "measured"
	assert emi_source.stop_count == 1
	assert emi_source.result_count == 1
	assert calibrated_source.start_count == 1
	assert calibrated_source.stop_count == 1
	assert calibrated_source.result_count == 0
	assert not any(
		isinstance(source, codecarbon_energy_module.CodeCarbonEnergySource)
		for source in collector._energy_sources
	)


def test_default_energy_is_unavailable_when_emi_is_unavailable(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	emi_source = _FakeEnergySource(energy_module.RunTelemetry.unavailable())
	calibrated_result = _valid_energy_result(0.75, "calibrated_process_cpu")
	calibrated_source = _FakeEnergySource(calibrated_result)
	collector = _default_energy_collector(
		monkeypatch, emi_source, calibrated_source
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == calibrated_result.energy_wh
	assert result.energy_status == "estimated"
	assert result.energy_source == "calibrated_process_cpu"
	assert emi_source.stop_count == 1
	assert calibrated_source.stop_count == 1
	assert calibrated_source.result_count == 1


def test_missing_calibration_falls_back_to_emi_with_diagnostics(
	tmp_path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	emi_result = _valid_energy_result(
		0.5,
		"windows_emi_v2",
		status="calculated",
	)
	emi_source = _FakeCheckpointEnergySource([emi_result], emi_result)
	calibrated_source = process_module.CalibratedProcessEnergySource(
		tmp_path / "missing-active.json"
	)
	collector = RunTelemetryCollector([emi_source, calibrated_source])

	collector.start()
	candidate_interval = collector.checkpoint()
	run_summary = collector.stop()

	for result in (candidate_interval, run_summary):
		assert result.energy_wh is not None
		assert result.energy_status == "calculated"
		assert result.energy_source == "windows_emi_v2"
		assert result.energy_unavailable_source == "calibrated_process_cpu"
		assert result.energy_unavailable_reason is not None
		assert "FileNotFoundError" in result.energy_unavailable_reason
		assert result.energy_fallback_source == "windows_emi_v2"


def test_missing_calibration_without_fallback_remains_unavailable(
	tmp_path,
) -> None:
	calibrated_source = process_module.CalibratedProcessEnergySource(
		tmp_path / "missing-active.json"
	)
	collector = RunTelemetryCollector([calibrated_source])

	collector.start()
	result = collector.stop()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.energy_unavailable_source == "calibrated_process_cpu"
	assert result.energy_unavailable_reason is not None
	assert result.energy_fallback_source is None


def test_default_energy_does_not_invoke_codecarbon_when_emi_is_unavailable(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	emi_source = _FakeEnergySource(energy_module.RunTelemetry.unavailable())
	calibrated_source = _FakeEnergySource(energy_module.RunTelemetry.unavailable())
	collector = _default_energy_collector(
		monkeypatch, emi_source, calibrated_source
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.energy_source == "none"
	assert result.energy_scope == "unavailable"
	assert result.energy_method == "unavailable"
	assert emi_source.stop_count == 1
	assert calibrated_source.stop_count == 1
	assert not any(
		isinstance(source, codecarbon_energy_module.CodeCarbonEnergySource)
		for source in collector._energy_sources
	)


def test_default_energy_is_unavailable_when_emi_start_raises(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	emi_source = _FakeEnergySource(
		energy_module.RunTelemetry.unavailable(),
		start_error=OSError("EMI unavailable"),
	)
	calibrated_source = _FakeEnergySource(
		_valid_energy_result(1.25, "calibrated_process_cpu")
	)
	collector = _default_energy_collector(
		monkeypatch, emi_source, calibrated_source
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 1.25
	assert result.energy_source == "calibrated_process_cpu"
	assert emi_source.stop_count == 0
	assert calibrated_source.stop_count == 1


def test_collector_uses_first_valid_energy_source() -> None:
	first_result = energy_module.RunTelemetry(
		energy_wh=2.0,
		energy_status="calculated",
		energy_source="first",
		energy_scope="first scope",
		energy_method="first method",
	)
	second_source = _FakeEnergySource(
		energy_module.RunTelemetry(
			energy_wh=3.0,
			energy_status="estimated",
			energy_source="second",
		)
	)
	collector = RunTelemetryCollector(
		[_FakeEnergySource(first_result), second_source]
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 2.0
	assert result.energy_status == "calculated"
	assert result.energy_source == "first"
	assert result.energy_scope == "first scope"
	assert result.energy_method == "first method"
	assert second_source.stop_count == 1


def test_collector_falls_back_when_first_energy_source_is_unavailable() -> None:
	second_result = energy_module.RunTelemetry(
		energy_wh=1.5,
		energy_status="estimated",
		energy_source="second",
		energy_scope="second scope",
		energy_method="second method",
	)
	collector = RunTelemetryCollector(
		[
			_FakeEnergySource(energy_module.RunTelemetry.unavailable()),
			_FakeEnergySource(second_result),
		]
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 1.5
	assert result.energy_status == "estimated"
	assert result.energy_source == "second"
	assert result.energy_scope == "second scope"
	assert result.energy_method == "second method"


def test_valid_first_energy_source_is_not_replaced_by_second() -> None:
	first_result = energy_module.RunTelemetry(
		energy_wh=0.25,
		energy_status="measured",
		energy_source="windows_emi",
	)
	collector = RunTelemetryCollector(
		[
			_FakeEnergySource(first_result),
			_FakeEnergySource(
				energy_module.RunTelemetry(
					energy_wh=99.0,
					energy_status="estimated",
					energy_source="fallback",
				)
			),
		]
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 0.25
	assert result.energy_status == "measured"
	assert result.energy_source == "windows_emi"


def test_collector_returns_unavailable_when_all_energy_sources_are_unavailable() -> None:
	collector = RunTelemetryCollector(
		[
			_FakeEnergySource(energy_module.RunTelemetry.unavailable()),
			_FakeEnergySource(energy_module.RunTelemetry.unavailable()),
		]
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.energy_source == "none"


def test_collector_accepts_zero_energy_as_valid() -> None:
	collector = RunTelemetryCollector(
		[
			_FakeEnergySource(
				energy_module.RunTelemetry(
					energy_wh=0.0,
					energy_status="calculated",
					energy_source="zero-delta",
				)
			),
			_FakeEnergySource(
				energy_module.RunTelemetry(
					energy_wh=2.0,
					energy_status="estimated",
					energy_source="fallback",
				)
			),
		]
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 0.0
	assert result.energy_status == "calculated"
	assert result.energy_source == "zero-delta"


def test_collector_continues_when_energy_source_raises() -> None:
	second_result = energy_module.RunTelemetry(
		energy_wh=0.75,
		energy_status="estimated",
		energy_source="second",
	)
	collector = RunTelemetryCollector(
		[
			_FakeEnergySource(
				energy_module.RunTelemetry.unavailable(),
				result_error=OSError("first source failed"),
			),
			_FakeEnergySource(second_result),
		]
	)

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 0.75
	assert result.energy_status == "estimated"
	assert result.energy_source == "second"


def test_collector_continues_when_first_source_start_raises() -> None:
	first_source = _FakeEnergySource(
		energy_module.RunTelemetry.unavailable(),
		start_error=OSError("first source could not start"),
	)
	second_source = _FakeEnergySource(
		energy_module.RunTelemetry(
			energy_wh=0.75,
			energy_status="estimated",
			energy_source="second",
		)
	)
	collector = RunTelemetryCollector([first_source, second_source])

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 0.75
	assert result.energy_source == "second"
	assert first_source.start_count == 1
	assert first_source.stop_count == 0
	assert second_source.start_count == 1
	assert second_source.stop_count == 1


def test_collector_stops_all_started_sources_when_a_stop_raises() -> None:
	first_source = _FakeEnergySource(
		energy_module.RunTelemetry.unavailable(),
		stop_error=OSError("first source could not stop"),
	)
	second_source = _FakeEnergySource(
		energy_module.RunTelemetry(
			energy_wh=1.25,
			energy_status="estimated",
			energy_source="second",
		)
	)
	collector = RunTelemetryCollector([first_source, second_source])

	collector.start()
	result = collector.stop()

	assert result.energy_wh == 1.25
	assert result.energy_source == "second"
	assert first_source.stop_count == 1
	assert second_source.stop_count == 1


def test_collector_checkpoints_sequential_segments_without_nested_collectors(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	first = _valid_energy_result(0.25, "windows_emi", status="calculated")
	second = _valid_energy_result(0.5, "windows_emi", status="calculated")
	source = _FakeCheckpointEnergySource([first], second)
	collector = RunTelemetryCollector([source])
	collector.start()
	monkeypatch.setattr(
		process_module,
		"RunTelemetryCollector",
		lambda: pytest.fail("Checkpoint must reuse the existing collector."),
	)

	interval_a = collector.checkpoint()
	workflow_result = collector.stop()

	assert interval_a.energy_wh == 0.25
	assert workflow_result.energy_wh == 0.75
	assert source.start_count == 1
	assert source.checkpoint_count == 1
	assert source.stop_count == 1
	assert interval_a.wall_time_seconds is not None
	assert workflow_result.wall_time_seconds is not None


def test_legacy_energy_source_is_not_reused_as_a_segment_delta() -> None:
	cumulative_result = _valid_energy_result(1.0, "legacy-source")
	source = _FakeEnergySource(cumulative_result)
	collector = RunTelemetryCollector([source])
	collector.start()

	interval = collector.checkpoint()
	final_interval = collector.stop()

	assert interval.energy_wh is None
	assert interval.energy_status == "unavailable"
	assert final_interval.energy_wh == 1.0
	assert final_interval.energy_source == "legacy-source"
	assert source.start_count == 1
	assert source.stop_count == 1


def test_emi_checkpoints_use_adjacent_counter_deltas_and_accept_zero(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	reader = _FakeEnergyCounter(
		[
			1_000_000_000_000,
			1_000_000_000_000,
			1_250_000_000_000,
		]
	)
	source = energy_module.WindowsEmiEnergySource(lambda: reader)
	source.start()

	interval_a = source.checkpoint()
	source.stop()
	interval_b = source.result()

	assert interval_a.energy_wh == 0.0
	assert interval_a.energy_status == "calculated"
	assert interval_b.energy_wh == pytest.approx(0.25)
	assert interval_b.energy_status == "calculated"
	assert interval_a.energy_wh + interval_b.energy_wh == pytest.approx(0.25)
	assert interval_a.energy_source == interval_b.energy_source == "fake_emi"
	assert reader.closed


def test_unavailable_emi_segment_remains_unavailable_without_fallback(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	reader = _FakeEnergyCounter(
		[
			1_000_000_000_000,
			OSError("counter read failed"),
			OSError("baseline reset failed"),
		]
	)
	source = energy_module.WindowsEmiEnergySource(lambda: reader)
	collector = RunTelemetryCollector([source])
	collector.start()

	interval = collector.checkpoint()

	assert interval.energy_wh is None
	assert interval.energy_status == "unavailable"
	assert interval.energy_source == "none"
	assert interval.energy_scope == "unavailable"
	assert collector.stop().energy_status == "unavailable"
	assert reader.closed


def test_emi_interval_failure_falls_back_and_later_interval_recovers(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	reader = _FakeEnergyCounter(
		[
			1_000_000_000_000,
			OSError("transient counter read failure"),
			1_100_000_000_000,
			1_300_000_000_000,
			1_400_000_000_000,
		]
	)
	emi_source = energy_module.WindowsEmiEnergySource(lambda: reader)
	fallback_a = _valid_energy_result(0.75, "calibrated_process_cpu")
	fallback_b = _valid_energy_result(0.5, "calibrated_process_cpu")
	fallback = _FakeCheckpointEnergySource(
		[fallback_a, fallback_b],
		_valid_energy_result(0.25, "calibrated_process_cpu"),
	)
	collector = RunTelemetryCollector([emi_source, fallback])
	collector.start()

	interval_a = collector.checkpoint()
	interval_b = collector.checkpoint()
	final_interval = collector.stop()

	assert interval_a.energy_wh == 0.75
	assert interval_a.energy_source == "calibrated_process_cpu"
	assert interval_b.energy_wh == pytest.approx(0.2)
	assert interval_b.energy_source == "fake_emi"
	assert "unavailable:" not in interval_b.energy_method
	assert final_interval.energy_wh == pytest.approx(1.5)
	assert final_interval.energy_source == "calibrated_process_cpu"
	assert fallback.checkpoint_count == 2
	assert fallback.start_count == 1
	assert fallback.stop_count == 1
	assert reader.closed


def test_supported_energy_counter_delta_is_converted_to_wh(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	reader = _FakeEnergyCounter([1_000_000_000_000, 3_500_000_000_000])
	source = WindowsEmiEnergySource(lambda: reader)

	source.start()
	source.stop()
	result = source.result()

	assert result.energy_wh == pytest.approx(2.5)
	assert result.energy_status == "calculated"
	assert result.energy_source == "fake_emi"
	assert result.energy_scope == reader.scope
	assert "pWh converted to Wh" in result.energy_method
	assert reader.closed


def test_v2_metadata_parses_channels_and_discovers_package_channel() -> None:
	channels = [
		("RAPL_Package0_PP1", 0),
		("RAPL_Package0_PKG", 0),
		("RAPL_Package0_DRAM", 0),
		("RAPL_Package0_PP0", 0),
	]
	reader = _v2_reader(channels, [])

	assert reader.source == "windows_emi_v2"
	assert reader._channels == channels
	assert reader._package_channel_index == 1
	assert "Windows EMI V2" in reader.scope
	assert "Microsoft PPM" in reader.scope
	assert "not process-level" in reader.scope
	assert "whole-laptop/outlet energy" in reader.scope.lower()


def test_v2_energy_uses_only_package_channel_and_converts_pwh_to_wh(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	channels = [
		("RAPL_Package0_DRAM", 0),
		("RAPL_Package0_PP0", 0),
		("RAPL_Package0_PKG", 0),
		("RAPL_Package0_PP1", 0),
	]
	reader = _v2_reader(
		channels,
		[
			[300, 400, 1_000_000_000_000, 500],
			[600, 900, 1_002_500_000_000, 1_500],
		],
	)
	source = WindowsEmiEnergySource(lambda: reader)

	source.start()
	source.stop()
	result = source.result()

	assert result.energy_wh == pytest.approx(0.0025)
	assert result.energy_status == "calculated"
	assert result.energy_source == "windows_emi_v2"
	assert "hardware-backed" in result.energy_method.lower()
	assert "Intel RAPL package-domain" in result.energy_method
	assert "not process-level" in result.energy_method.lower()
	assert result.energy_scope == reader.scope


@pytest.mark.parametrize(
	"channels",
	[
		[("RAPL_Package0_PKG", 1)],
		[("RAPL_Package0_DRAM", 0)],
	],
)
def test_v2_unsupported_unit_or_missing_package_is_rejected(
	channels: list[tuple[str, int]],
) -> None:
	reader = energy_module._WindowsEmiCounterReader()
	metadata = _v2_metadata(channels)
	responses = {
		energy_module._EMI_IOCTL_VERSION: (2).to_bytes(2, "little"),
		energy_module._EMI_IOCTL_METADATA_SIZE: len(metadata).to_bytes(4, "little"),
		energy_module._EMI_IOCTL_METADATA: metadata,
	}
	reader._device_io_control = lambda code, output_size: responses[code]

	with pytest.raises(OSError):
		reader._validate_metadata()


@pytest.mark.parametrize(
	"corrupt",
	[
		lambda metadata: metadata[: -1],
		lambda metadata: metadata[:66] + (2).to_bytes(2, "little") + metadata[68:],
		lambda metadata: metadata[:72] + (500).to_bytes(2, "little") + metadata[74:],
	],
)
def test_v2_malformed_metadata_is_rejected(corrupt) -> None:
	reader = energy_module._WindowsEmiCounterReader()
	metadata = corrupt(_v2_metadata([("RAPL_Package0_PKG", 0)]))
	responses = {
		energy_module._EMI_IOCTL_VERSION: (2).to_bytes(2, "little"),
		energy_module._EMI_IOCTL_METADATA_SIZE: len(metadata).to_bytes(4, "little"),
		energy_module._EMI_IOCTL_METADATA: metadata,
	}
	reader._device_io_control = lambda code, output_size: responses[code]

	with pytest.raises(OSError):
		reader._validate_metadata()


def test_v2_device_io_control_failure_is_nonblocking(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")

	class FailingReader(_FakeEnergyCounter):
		def open(self) -> None:
			raise OSError("DeviceIoControl failed")

	reader = FailingReader([])
	source = WindowsEmiEnergySource(lambda: reader)

	source.start()
	source.stop()
	result = source.result()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.energy_source == "none"
	assert reader.closed


def test_supported_energy_counter_allows_valid_zero_delta(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	source = WindowsEmiEnergySource(lambda: _FakeEnergyCounter([123, 123]))

	source.start()
	source.stop()

	assert source.result().energy_wh == 0.0
	assert source.result().energy_status == "calculated"


def test_energy_counter_is_unavailable_outside_windows(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "linux")
	source = WindowsEmiEnergySource(
		lambda: pytest.fail("No source should be constructed off Windows")
	)

	source.start()
	source.stop()
	result = source.result()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.energy_source == "none"
	assert result.energy_method == "unavailable"
	assert result.energy_scope == "unavailable"


@pytest.mark.parametrize(
	"readings",
	[
		[OSError("permission denied")],
		[100, 50],
		[100, "malformed"],
		[100, ValueError("counter unavailable")],
	],
)
def test_energy_counter_failures_remain_unavailable(
	monkeypatch: pytest.MonkeyPatch,
	readings: list[object],
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	source = WindowsEmiEnergySource(lambda: _FakeEnergyCounter(readings))

	source.start()
	source.stop()
	result = source.result()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"
	assert result.energy_wh != 0


def test_energy_source_failure_does_not_break_run_collector(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("automl.telemetry_components.energy.sys.platform", "win32")
	collector = RunTelemetryCollector(
		[
			WindowsEmiEnergySource(
				lambda: _FakeEnergyCounter([OSError("energy device unavailable")])
			)
		]
	)

	collector.start()
	result = collector.stop()

	assert result.wall_time_seconds is not None
	assert result.cpu_time_status in {"calculated", "unavailable"}
	assert result.energy_wh is None
	assert result.energy_status == "unavailable"


def test_energy_source_api_failure_does_not_break_training(
	monkeypatch: pytest.MonkeyPatch,
	successful_training: None,
) -> None:
	class FailingEnergySource:
		def start(self) -> None:
			raise PermissionError("EMI access denied")

		def stop(self) -> None:
			raise OSError("EMI unavailable")

		def result(self):
			raise OSError("EMI result unavailable")

	monkeypatch.setattr(
		process_module,
		"WindowsEmiEnergySource",
		FailingEnergySource,
	)

	result = _trainer().train()

	assert result["score"] == pytest.approx(0.5)
	assert result["resource_telemetry"].energy_wh is None
	assert result["resource_telemetry"].energy_status == "unavailable"


@pytest.fixture
def successful_training(monkeypatch: pytest.MonkeyPatch) -> None:
	class FakeAutoML:
		best_estimator = "fake_model"
		model = RandomForestClassifier(n_estimators=1)
		best_config = {"n_estimators": 1}

		def fit(self, x_train, y_train, **kwargs):
			self.task = kwargs["task"]
			return self

		def predict(self, features):
			return [0] * len(features)

	monkeypatch.setattr(trainer_module, "AutoML", FakeAutoML)


def _trainer() -> AutoMLTrainer:
	data = pd.DataFrame({"feature": list(range(20)), "target": [0, 1] * 10})
	return AutoMLTrainer(
		data,
		target_column="target",
		time_budget=10,
		algorithm_mode="baseline",
	)


def test_telemetry_failure_does_not_break_training(
	monkeypatch: pytest.MonkeyPatch,
	successful_training: None,
) -> None:
	class FailingCollector:
		def start(self):
			raise RuntimeError("telemetry start failed")

		def stop(self):
			raise RuntimeError("telemetry stop failed")

	monkeypatch.setattr(trainer_module, "RunTelemetryCollector", FailingCollector)
	trainer = _trainer()

	result = trainer.train()

	assert result["score"] == pytest.approx(0.5)
	assert result["resource_telemetry"].energy_status == "unavailable"
	assert trainer.telemetry_summary == result["resource_telemetry"]


def test_training_exception_still_finalizes_telemetry(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	class FailingAutoML:
		best_estimator = "fake_model"

		def fit(self, x_train, y_train, **kwargs):
			raise ValueError("training failed")

	monkeypatch.setattr(trainer_module, "AutoML", FailingAutoML)
	trainer = _trainer()

	with pytest.raises(RuntimeError, match="FLAML training failed: training failed"):
		trainer.train()
	assert trainer.telemetry_summary.wall_time_status == "measured"
	assert trainer.telemetry_summary.wall_time_seconds is not None
	assert trainer.telemetry_summary.wall_time_seconds >= 0


class _FakeCodeCarbonTracker:
	def __init__(
		self,
		*,
		cpu_energy: object = 0.00125,
		tracking_mode: str = "process",
		cpu_model: str | None = "Example CPU",
		cpu_mode: str = "cpu_load",
		cpu_tracking_mode: str = "process",
		tdp_watts: float | None = 130.0,
		start_error: Exception | None = None,
		stop_error: Exception | None = None,
	) -> None:
		self._start_time = None
		self._conf = {"cpu_physical_count": 2}
		self._hardware = [
			SimpleNamespace(
				_mode=cpu_mode,
				_tracking_mode=cpu_tracking_mode,
				_is_generic_tdp=False,
				_model=cpu_model,
				_tdp=tdp_watts,
			)
		]
		self._final_data = SimpleNamespace(
			tracking_mode=tracking_mode,
			cpu_model=cpu_model,
		)
		if cpu_energy is not _MISSING:
			self._final_data.cpu_energy = cpu_energy
		self._start_error = start_error
		self._stop_error = stop_error
		self.start_count = 0
		self.stop_count = 0

	@property
	def final_emissions_data(self):
		return self._final_data

	def start(self) -> None:
		self.start_count += 1
		if self._start_error is not None:
			raise self._start_error
		self._start_time = 1.0

	def stop(self) -> None:
		self.stop_count += 1
		if self._stop_error is not None:
			raise self._stop_error


_MISSING = object()


def _install_fake_codecarbon(
	monkeypatch: pytest.MonkeyPatch,
	*,
	registry_tdp: float | None = 65.0,
	cached_tdp_model: str | None = "Example CPU",
	cached_tdp_watts: float | None = 65.0,
	**tracker_kwargs: object,
) -> tuple[list[object], list[_FakeCodeCarbonTracker]]:
	constructor_kwargs: list[object] = []
	trackers: list[_FakeCodeCarbonTracker] = []

	class FakeTDP:
		def __init__(self) -> None:
			self.model = cached_tdp_model
			self.tdp = cached_tdp_watts
			self.registry_lookups: list[str] = []

		def _get_cpu_power_from_registry(self, cpu_model_raw: str) -> float | None:
			self.registry_lookups.append(cpu_model_raw)
			return registry_tdp

	fake_tdp = FakeTDP()

	def tracker_factory(**kwargs):
		constructor_kwargs.append(kwargs)
		tracker = _FakeCodeCarbonTracker(**tracker_kwargs)
		tracker._cached_tdp = fake_tdp
		trackers.append(tracker)
		return tracker

	import codecarbon as installed_codecarbon
	from codecarbon.core import hardware_cache

	fake_module = ModuleType("codecarbon")
	fake_module.__path__ = installed_codecarbon.__path__
	fake_module.OfflineEmissionsTracker = tracker_factory
	monkeypatch.setitem(sys.modules, "codecarbon", fake_module)
	monkeypatch.setattr(
		codecarbon_energy_module.importlib.metadata,
		"version",
		lambda package: "3.3.2",
	)
	monkeypatch.setattr(
		hardware_cache,
		"get_cached_tdp",
		lambda cpu_module: fake_tdp,
	)
	return constructor_kwargs, trackers


def _start_and_stop_codecarbon(source) -> energy_module.RunTelemetry:
	source.start()
	source.stop()
	return source.result()


def test_codecarbon_source_construction_is_lazy(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	constructor_kwargs, trackers = _install_fake_codecarbon(monkeypatch)

	source = codecarbon_energy_module.CodeCarbonEnergySource()

	assert constructor_kwargs == []
	assert trackers == []
	assert callable(source.start)
	assert callable(source.stop)
	assert callable(source.result)


def test_codecarbon_source_remains_available_for_explicit_injection(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	_, trackers = _install_fake_codecarbon(monkeypatch)
	source = codecarbon_energy_module.CodeCarbonEnergySource()
	collector = RunTelemetryCollector(energy_sources=[source])

	collector.start()
	result = collector.stop()

	assert collector._energy_sources == (source,)
	assert result.energy_wh == pytest.approx(1.25)
	assert result.energy_status == "estimated"
	assert result.energy_source == "codecarbon_cpu_load"
	assert trackers[0].start_count == 1
	assert trackers[0].stop_count == 1


def test_codecarbon_source_reports_process_cpu_estimate(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	constructor_kwargs, trackers = _install_fake_codecarbon(monkeypatch)
	source = codecarbon_energy_module.CodeCarbonEnergySource(
		sampling_interval_seconds=2.5
	)

	source.start()
	assert trackers[0].start_count == 1
	assert source.result().energy_status == "unavailable"
	source.stop()
	result = source.result()

	assert result.energy_wh == pytest.approx(1.25)
	assert result.energy_status == "estimated"
	assert result.energy_source == "codecarbon_cpu_load"
	assert result.energy_scope == "process-attributed CPU energy"
	for expected in (
		"CodeCarbon 3.3.2",
		"process tracking",
		"CPU-load/TDP",
		"2.5 s",
		"Example CPU",
		"65 W",
	):
		assert expected in result.energy_method
	assert trackers[0]._cached_tdp.registry_lookups == ["Example CPU"]
	assert constructor_kwargs == [
		{
			"country_iso_code": "USA",
			"tracking_mode": "process",
			"output_methods": [],
			"emissions_endpoint": None,
			"force_mode_cpu_load": True,
			"measure_power_secs": 2.5,
		}
	]
	assert trackers[0].stop_count == 1


def test_codecarbon_source_accepts_zero_cpu_energy(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	_install_fake_codecarbon(monkeypatch, cpu_energy=0.0)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	result = _start_and_stop_codecarbon(source)

	assert result.energy_wh == 0.0
	assert result.energy_status == "estimated"


@pytest.mark.parametrize(
	"cpu_energy",
	[_MISSING, float("nan"), float("inf"), -0.001],
	ids=["missing", "nan", "infinity", "negative"],
)
def test_codecarbon_source_rejects_invalid_cpu_energy(
	monkeypatch: pytest.MonkeyPatch,
	cpu_energy: object,
) -> None:
	_install_fake_codecarbon(monkeypatch, cpu_energy=cpu_energy)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	result = _start_and_stop_codecarbon(source)

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"


@pytest.mark.parametrize(
	"tracker_kwargs",
	[
		{"tracking_mode": "machine"},
		{"cpu_tracking_mode": "machine"},
		{"cpu_mode": "intel_rapl"},
		{"cpu_model": None},
		{"tdp_watts": None},
		{"tdp_watts": 120.0},
	],
	ids=[
		"final-tracking-mode",
		"cpu-tracking-mode",
		"hardware-backend",
		"missing-model",
		"missing-tdp",
		"tdp-registry-mismatch",
	],
)
def test_codecarbon_source_requires_verified_cpu_provenance(
	monkeypatch: pytest.MonkeyPatch,
	tracker_kwargs: dict[str, object],
) -> None:
	_install_fake_codecarbon(monkeypatch, **tracker_kwargs)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	result = _start_and_stop_codecarbon(source)

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"


@pytest.mark.parametrize(
	"tdp_kwargs",
	[
		{"registry_tdp": None, "cached_tdp_watts": 96.0},
		{"cached_tdp_model": "Different CPU"},
		{"cached_tdp_watts": 96.0},
	],
	ids=["unmatched-registry-default", "cached-model-mismatch", "cached-tdp-mismatch"],
)
def test_codecarbon_source_rejects_unmatched_or_default_tdp(
	monkeypatch: pytest.MonkeyPatch,
	tdp_kwargs: dict[str, object],
) -> None:
	_install_fake_codecarbon(monkeypatch, **tdp_kwargs)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	result = _start_and_stop_codecarbon(source)

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"


def test_codecarbon_source_rejects_cpu_model_mismatch(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	_install_fake_codecarbon(monkeypatch, cpu_model="Different final model")
	source = codecarbon_energy_module.CodeCarbonEnergySource()
	source.start()
	source._tracker._final_data.cpu_model = "Other CPU"
	source.stop()

	result = source.result()

	assert result.energy_wh is None
	assert result.energy_status == "unavailable"


def test_codecarbon_stop_before_start_and_result_before_completion_are_safe(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	_, trackers = _install_fake_codecarbon(monkeypatch)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	assert source.result().energy_status == "unavailable"
	source.stop()
	source.stop()
	assert source.result().energy_wh is None
	assert trackers == []


def test_codecarbon_repeated_stop_is_idempotent(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	_, trackers = _install_fake_codecarbon(monkeypatch)
	source = codecarbon_energy_module.CodeCarbonEnergySource()
	source.start()

	source.stop()
	result = source.result()
	source.stop()

	assert source.result() == result
	assert trackers[0].stop_count == 1


def test_codecarbon_tracker_start_failure_is_warning_only(
	monkeypatch: pytest.MonkeyPatch,
	caplog: pytest.LogCaptureFixture,
) -> None:
	_, trackers = _install_fake_codecarbon(
		monkeypatch, start_error=RuntimeError("tracker start failed")
	)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	source.start()
	source.stop()

	assert source.result().energy_status == "unavailable"
	assert trackers[0].stop_count == 0
	assert "Could not start CodeCarbon energy tracking" in caplog.text


def test_codecarbon_tracker_stop_failure_is_warning_only(
	monkeypatch: pytest.MonkeyPatch,
	caplog: pytest.LogCaptureFixture,
) -> None:
	_, trackers = _install_fake_codecarbon(
		monkeypatch, stop_error=RuntimeError("tracker stop failed")
	)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	source.start()
	source.stop()

	assert source.result().energy_status == "unavailable"
	assert "Could not finalize CodeCarbon energy tracking" in caplog.text


def test_codecarbon_final_data_error_is_warning_only(
	monkeypatch: pytest.MonkeyPatch,
	caplog: pytest.LogCaptureFixture,
) -> None:
	_, trackers = _install_fake_codecarbon(monkeypatch)

	def raise_result_error(_tracker):
		raise RuntimeError("final result unavailable")

	source = codecarbon_energy_module.CodeCarbonEnergySource()
	source.start()
	monkeypatch.setattr(
		_FakeCodeCarbonTracker,
		"final_emissions_data",
		property(raise_result_error),
	)
	source.stop()

	assert source.result().energy_status == "unavailable"
	assert "Could not finalize CodeCarbon energy tracking" in caplog.text


def test_codecarbon_missing_final_data_is_unavailable(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	_, trackers = _install_fake_codecarbon(monkeypatch)
	source = codecarbon_energy_module.CodeCarbonEnergySource()
	source.start()
	trackers[0]._final_data = None

	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"


def test_codecarbon_import_failure_is_warning_only(
	monkeypatch: pytest.MonkeyPatch,
	caplog: pytest.LogCaptureFixture,
) -> None:
	monkeypatch.setitem(sys.modules, "codecarbon", None)
	source = codecarbon_energy_module.CodeCarbonEnergySource()

	source.start()
	source.stop()

	assert source.result().energy_wh is None
	assert source.result().energy_status == "unavailable"
	assert "Could not start CodeCarbon energy tracking" in caplog.text


def test_telemetry_does_not_change_mysql_history_columns() -> None:
	assert list(Experiment.__table__.columns.keys()) == [
		"id",
		"experiment_id",
		"dataset_name",
		"task_type",
		"best_model",
		"score",
		"training_time",
		"cpu",
		"ram",
		"timestamp",
		"target_column",
		"metric_used",
		"time_budget",
		"train_samples",
		"validation_samples",
		"test_samples",
		"random_seed",
	]
