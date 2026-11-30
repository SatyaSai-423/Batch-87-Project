"""Run an isolated, hardware-backed process-energy calibration study on Windows."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import random
import sys
import threading
import time
import uuid
import zlib
from typing import Any, Callable

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
	sys.path.insert(0, str(PROJECT_ROOT))

from automl.telemetry_components.calibrated_energy import (
	ENERGY_NOISE_QUANTILE,
	FIT_FAMILIES,
	MIN_VALID_RUNS,
	REPETITIONS_PER_FAMILY,
	VALIDATION_FAMILIES,
	WORKLOAD_FAMILY_SPLIT,
	CalibrationDataError,
	CalibrationObservation,
	counter_delta_wh,
	current_machine_metadata,
	default_calibration_directory,
	deterministic_family_split,
	empirical_noise_floor_wh,
	fit_beta_cpu,
	make_calibration_record,
	make_observation,
	save_calibration_record,
	validate_model,
)
from automl.telemetry_components.energy import _WindowsEmiCounterReader


LOGGER = logging.getLogger("automl.energy_calibration")
_CHILD_MONITOR_INTERVAL_SECONDS = 0.02
_NOISE_CONTROL_PAIRS = 10
_WORKLOAD_SEED = 731_029
_DEFAULT_DURATION_SECONDS = 10.0
_MIN_DURATION_SECONDS = 5.0


@dataclass(frozen=True)
class IntervalMeasurement:
	"""Counter and current-process measurements for one interval."""

	wall_seconds: float
	process_cpu_seconds: float
	package_energy_wh: float


def _integer_arithmetic(deadline: float) -> None:
	value = 1
	while time.monotonic() < deadline:
		for operand in range(1, 2000):
			value = (value * 33 + operand) % 1_000_000_007


def _float_trigonometry(deadline: float) -> None:
	from math import cos, sin

	value = 0.0
	while time.monotonic() < deadline:
		for index in range(1, 500):
			value += sin(index * 0.001) * cos(index * 0.002)


def _hash_chain(deadline: float) -> None:
	import hashlib

	value = b"BudgetAwareAutoML deterministic calibration workload"
	while time.monotonic() < deadline:
		for _ in range(500):
			value = hashlib.sha256(value).digest()


def _sort_batches(deadline: float) -> None:
	rng = random.Random(_WORKLOAD_SEED)
	while time.monotonic() < deadline:
		values = [rng.randrange(1_000_000) for _ in range(2048)]
		values.sort()


def _byte_compression(deadline: float) -> None:
	payload = (b"calibration-data-0123456789" * 8192)
	while time.monotonic() < deadline:
		compressed = zlib.compress(payload, level=6)
		zlib.decompress(compressed)


def _matrix_rows(deadline: float) -> None:
	size = 48
	matrix = [[(row * 17 + column * 13) % 101 for column in range(size)] for row in range(size)]
	vector = [index % 97 for index in range(size)]
	while time.monotonic() < deadline:
		result = [
			sum(value * vector[column] for column, value in enumerate(row))
			for row in matrix
		]
		vector = [value % 100_003 for value in result]


WORKLOADS: dict[str, Callable[[float], None]] = {
	"integer_arithmetic": _integer_arithmetic,
	"float_trigonometry": _float_trigonometry,
	"hash_chain": _hash_chain,
	"sort_batches": _sort_batches,
	"byte_compression": _byte_compression,
	"matrix_rows": _matrix_rows,
}


def machine_metadata() -> dict[str, Any]:
	"""Capture machine identity needed to bind a calibration to its environment."""
	return current_machine_metadata()


def _cpu_seconds(process: psutil.Process) -> float:
	cpu_times = process.cpu_times()
	value = float(cpu_times.user + cpu_times.system)
	if not math.isfinite(value) or value < 0:
		raise CalibrationDataError("Current-process CPU time is invalid.")
	return value


def _measure_interval(
	reader: _WindowsEmiCounterReader,
	process: psutil.Process,
	duration_seconds: float,
	*,
	workload: Callable[[float], None] | None = None,
	child_process_detected: threading.Event | None = None,
	child_monitor_error: list[str] | None = None,
) -> IntervalMeasurement:
	start_pwh = reader.read_energy_pwh()
	start_cpu = _cpu_seconds(process)
	started_at = time.monotonic()
	deadline = started_at + duration_seconds

	if workload is None:
		time.sleep(duration_seconds)
	else:
		stop_monitor = threading.Event()

		def monitor_children() -> None:
			try:
				if process.children(recursive=True):
					child_process_detected.set()
				while not stop_monitor.wait(_CHILD_MONITOR_INTERVAL_SECONDS):
					if process.children(recursive=True):
						child_process_detected.set()
			except Exception as error:
				child_monitor_error.append(f"{type(error).__name__}: {error}")

		child_process_detected = child_process_detected or threading.Event()
		child_monitor_error = child_monitor_error if child_monitor_error is not None else []
		try:
			if process.children(recursive=True):
				child_process_detected.set()
		except Exception as error:
			child_monitor_error.append(f"{type(error).__name__}: {error}")
		monitor = threading.Thread(
			target=monitor_children,
			name="energy-calibration-child-monitor",
			daemon=True,
		)
		monitor.start()
		try:
			workload(deadline)
		finally:
			stop_monitor.set()
			monitor.join(timeout=1.0)
			if monitor.is_alive():
				child_monitor_error.append("Child-process monitor did not stop promptly.")

	ended_at = time.monotonic()
	end_cpu = _cpu_seconds(process)
	end_pwh = reader.read_energy_pwh()
	wall_seconds = ended_at - started_at
	cpu_seconds = end_cpu - start_cpu
	if not math.isfinite(wall_seconds) or wall_seconds <= 0:
		raise CalibrationDataError("Measured interval wall time is invalid.")
	if not math.isfinite(cpu_seconds) or cpu_seconds < 0:
		raise CalibrationDataError("Measured current-process CPU-time delta is invalid.")
	return IntervalMeasurement(
		wall_seconds=wall_seconds,
		process_cpu_seconds=cpu_seconds,
		package_energy_wh=counter_delta_wh(start_pwh, end_pwh),
	)


def _run_idle_control_pair(
	reader: _WindowsEmiCounterReader,
	process: psutil.Process,
	duration_seconds: float,
) -> tuple[IntervalMeasurement, IntervalMeasurement]:
	return (
		_measure_interval(reader, process, duration_seconds),
		_measure_interval(reader, process, duration_seconds),
	)


def _jsonable_observation(observation: CalibrationObservation) -> dict[str, Any]:
	return asdict(observation)


def run_calibration(
	*,
	duration_seconds: float = _DEFAULT_DURATION_SECONDS,
	output_directory: Path | None = None,
	reader: _WindowsEmiCounterReader | None = None,
	process: psutil.Process | None = None,
	workloads: dict[str, Callable[[float], None]] | None = None,
) -> dict[str, Any]:
	"""Collect the registered study, validate a model, and persist only on pass."""
	if sys.platform != "win32":
		raise CalibrationDataError("Process-energy calibration requires Windows EMI hardware.")
	if (
		isinstance(duration_seconds, bool)
		or not isinstance(duration_seconds, (int, float))
		or not math.isfinite(duration_seconds)
		or duration_seconds < _MIN_DURATION_SECONDS
	):
		raise CalibrationDataError(
			f"Calibration interval must be at least {_MIN_DURATION_SECONDS:g} seconds."
		)
	duration_seconds = float(duration_seconds)
	workloads = workloads or WORKLOADS
	deterministic_family_split(tuple(workloads))
	output_directory = output_directory or default_calibration_directory()
	output_directory.mkdir(parents=True, exist_ok=True)
	calibration_id = str(uuid.uuid4())
	artifact_path = output_directory / f"study-{calibration_id}.json"
	active_path = output_directory / "active.json"
	machine = machine_metadata()
	reader = reader or _WindowsEmiCounterReader()
	process = process or psutil.Process()
	observations: list[CalibrationObservation] = []
	idle_rates: list[float] = []
	captured_at = datetime.now(timezone.utc).isoformat()
	run_order: list[tuple[str, int]] = [
		(family, repetition)
		for family in (*FIT_FAMILIES, *VALIDATION_FAMILIES)
		for repetition in range(1, REPETITIONS_PER_FAMILY + 1)
	]
	random.Random(_WORKLOAD_SEED).shuffle(run_order)

	try:
		reader.open()
		for _ in range(_NOISE_CONTROL_PAIRS):
			first, second = _run_idle_control_pair(reader, process, duration_seconds)
			idle_rates.extend(
				(
					first.package_energy_wh / first.wall_seconds,
					second.package_energy_wh / second.wall_seconds,
				)
			)
		noise_floor = empirical_noise_floor_wh(idle_rates, duration_seconds)

		for family, repetition in run_order:
			run_id = str(uuid.uuid4())
			idle_interval: IntervalMeasurement | None = None
			workload_interval: IntervalMeasurement | None = None
			child_detected = threading.Event()
			monitor_errors: list[str] = []
			measurement_error: str | None = None
			try:
				idle_interval = _measure_interval(reader, process, duration_seconds)
				workload_interval = _measure_interval(
					reader,
					process,
					duration_seconds,
					workload=workloads[family],
					child_process_detected=child_detected,
					child_monitor_error=monitor_errors,
				)
				if monitor_errors:
					measurement_error = "Child-process monitoring failed: " + "; ".join(monitor_errors)
			except Exception as error:
				measurement_error = f"{type(error).__name__}: {error}"

			observations.append(
				make_observation(
					run_id=run_id,
					workload_family=family,
					repetition=repetition,
					process_cpu_seconds=(
						workload_interval.process_cpu_seconds
						if workload_interval is not None else None
					),
					wall_seconds=(
						workload_interval.wall_seconds
						if workload_interval is not None else None
					),
					package_energy_wh=(
						workload_interval.package_energy_wh
						if workload_interval is not None else None
					),
					idle_energy_wh=(
						idle_interval.package_energy_wh
						if idle_interval is not None else None
					),
					idle_duration_seconds=(
						idle_interval.wall_seconds
						if idle_interval is not None else None
					),
					noise_floor_wh=noise_floor,
					child_process_detected=child_detected.is_set(),
					measurement_error=measurement_error,
				)
			)

		fit_observations = [
			item for item in observations
			if item.workload_family in FIT_FAMILIES and item.is_valid
		]
		validation_observations = [
			item for item in observations
			if item.workload_family in VALIDATION_FAMILIES and item.is_valid
		]
		exclusions = [
			_jsonable_observation(item)
			for item in observations
			if not item.is_valid
		]
		result: dict[str, Any] = {
			"calibration_id": calibration_id,
			"captured_at": captured_at,
			"machine_metadata": machine,
			"emi_source": getattr(reader, "source", "Windows EMI"),
			"emi_scope": getattr(reader, "scope", "Intel RAPL package domain"),
			"workload_duration_target_seconds": duration_seconds,
			"noise_control_pairs": _NOISE_CONTROL_PAIRS,
			"noise_floor_quantile": ENERGY_NOISE_QUANTILE,
			"noise_floor_wh": noise_floor,
			"idle_control_rates_wh_per_second": idle_rates,
			"workload_family_split": WORKLOAD_FAMILY_SPLIT,
			"minimum_valid_runs": MIN_VALID_RUNS,
			"observations": [_jsonable_observation(item) for item in observations],
			"excluded_observations": exclusions,
			"validation_metrics": None,
			"acceptance_result": False,
			"active_record_reference": None,
		}
		active_record = None

		if len(observations) == MIN_VALID_RUNS and len(fit_observations) == 40 and len(validation_observations) == 20:
			try:
				beta = fit_beta_cpu(fit_observations)
				metrics = validate_model(
					beta,
					fit_observations,
					validation_observations,
					noise_floor,
				)
				result["beta_cpu_watts"] = beta
				result["validation_metrics"] = metrics
				result["acceptance_result"] = bool(metrics["accepted"])
				if metrics["accepted"]:
					active_record = make_calibration_record(
						calibration_id=calibration_id,
						calibrated_at=result["captured_at"],
						machine_metadata=machine,
						fit_observations=fit_observations,
						validation_observations=validation_observations,
						beta_cpu_watts=beta,
						validation_metrics=metrics,
						noise_floor_wh=noise_floor,
						raw_study_reference=artifact_path.name,
					)
					result["active_record_reference"] = active_path.name
			except CalibrationDataError as error:
				result["calibration_error"] = str(error)
		else:
			result["calibration_error"] = (
				"Study did not contain 60 valid observations split into 40 fit and 20 "
				"held-out validation observations."
			)

		_write_json_atomically(artifact_path, result)
		if active_record is not None:
			try:
				save_calibration_record(active_path, active_record)
			except Exception as error:
				result["active_record_reference"] = None
				result["persistence_error"] = f"{type(error).__name__}: {error}"
				_write_json_atomically(artifact_path, result)
		return result
	except Exception as error:
		failed_result = {
			"calibration_id": calibration_id,
			"captured_at": captured_at,
			"machine_metadata": machine,
			"workload_family_split": WORKLOAD_FAMILY_SPLIT,
			"observations": [_jsonable_observation(item) for item in observations],
			"acceptance_result": False,
			"active_record_reference": None,
			"failure_reason": f"{type(error).__name__}: {error}",
		}
		_write_json_atomically(artifact_path, failed_result)
		return failed_result
	finally:
		try:
			reader.close()
		except Exception:
			LOGGER.warning("Could not close the Windows EMI calibration reader.", exc_info=True)


def _write_json_atomically(path: Path, payload: dict[str, Any]) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	temporary_path: Path | None = None
	try:
		with open(path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp"), "x", encoding="utf-8") as output:
			temporary_path = Path(output.name)
			json.dump(payload, output, indent=2, sort_keys=True)
			output.write("\n")
			output.flush()
			os.fsync(output.fileno())
		os.replace(temporary_path, path)
	except Exception:
		if temporary_path is not None:
			temporary_path.unlink(missing_ok=True)
		raise


def main() -> int:
	"""CLI entry point; calibration is opt-in and separate from normal training."""
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument(
		"--duration-seconds",
		type=float,
		default=_DEFAULT_DURATION_SECONDS,
		help="Duration for each idle and workload interval (minimum 5 seconds).",
	)
	parser.add_argument(
		"--output-directory",
		type=Path,
		default=None,
		help="Override the machine-local calibration artifact directory.",
	)
	arguments = parser.parse_args()
	logging.basicConfig(level=logging.INFO)
	try:
		result = run_calibration(
			duration_seconds=arguments.duration_seconds,
			output_directory=arguments.output_directory,
		)
	except Exception as error:
		LOGGER.error("Calibration study failed: %s", error, exc_info=True)
		return 1
	print(json.dumps(
		{
			"calibration_id": result["calibration_id"],
			"valid_observations": sum(
				item["exclusion_reason"] is None for item in result["observations"]
			),
			"acceptance_result": result["acceptance_result"],
			"active_record_reference": result["active_record_reference"],
		},
		indent=2,
	))
	return 0 if result["active_record_reference"] is not None else 2


if __name__ == "__main__":
	raise SystemExit(main())
