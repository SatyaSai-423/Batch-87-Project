"""Generic interface for run-level energy sources."""

from typing import Protocol

from .models import RunTelemetry


class EnergySource(Protocol):
	def start(self) -> None: ...

	def stop(self) -> None: ...

	def result(self) -> RunTelemetry: ...


class CheckpointableEnergySource(EnergySource, Protocol):
	"""An energy source that can return sequential segment deltas."""

	def checkpoint(self) -> RunTelemetry: ...
