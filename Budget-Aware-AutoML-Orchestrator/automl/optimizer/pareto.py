"""Pareto analysis and post-search selection of Optuna fidelity-stage records."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from numbers import Real
from typing import Any

from automl.carbon import CarbonIntensity, carbon_from_energy_record

from .fidelity import (
	FIDELITY_LEVELS,
	_energy_method_comparison_key,
	candidate_energy_comparison_issue,
	candidate_energy_records_comparable,
)

PRIMARY_PARETO_FIDELITY = "high"
PRIMARY_PARETO_RESOURCE_FRACTION = dict(FIDELITY_LEVELS)[PRIMARY_PARETO_FIDELITY]
# Selection-only tolerance; Pareto dominance uses the separate analysis tolerance.
SELECTION_QUALITY_TOLERANCE = 0.02
_CANDIDATE_FIELDS = (
	"trial_number",
	"model_family",
	"task_type",
	"fidelity",
	"resource",
	"validation_score",
	"quality_metric",
	"data_split_id",
	"energy_wh",
	"energy_status",
	"energy_source",
	"energy_scope",
	"energy_method",
	"energy_measurement_type",
	"measurement_boundary",
	"carbon",
)
_EXECUTION_FIELDS = (
	"status",
	"state",
	"trial_status",
	"budget_status",
	"promotion_decision",
	"deadline_crossed",
)


@dataclass(frozen=True)
class ParetoCandidate:
	"""A validated Optuna candidate-stage record used only for analysis."""

	trial_number: int
	model_family: str
	task_type: str
	fidelity: str
	resource: Mapping[str, Any]
	validation_metric: str
	validation_score: float
	data_split_id: str
	energy_wh: float
	energy_status: str
	energy_source: str
	energy_scope: str
	energy_method: str
	measurement_boundary: str
	energy_measurement_type: str
	trial_status: str
	budget_status: str
	trial_parameters: Mapping[str, Any] | None = None
	carbon_record: Mapping[str, Any] | None = None
	carbon_gco2e: float | None = None
	carbon_status: str = "unavailable"
	carbon_unit: str = "gCO2e"
	carbon_intensity_value: float | None = None
	carbon_intensity_unit: str | None = None
	carbon_intensity_gco2e_per_kwh: float | None = None
	carbon_intensity_source: str | None = None
	carbon_intensity_region: str | None = None
	carbon_scope: str | None = None
	carbon_calculation_method: str | None = None


@dataclass(frozen=True)
class ExcludedParetoCandidate:
	"""A rejected record and its stable reason for exclusion."""

	candidate: Mapping[str, Any]
	reason: str


@dataclass(frozen=True)
class ParetoProvenanceGroup:
	"""One homogeneous comparison stratum and its independent Pareto results."""

	group_id: str
	task_type: str
	data_split_id: str
	validation_metric: str
	fidelity: str
	measurement_boundary: str
	energy_measurement_type: str
	energy_source: str
	energy_scope: str
	energy_method: str
	carbon_intensity_value: float | None
	carbon_intensity_unit: str | None
	carbon_intensity_gco2e_per_kwh: float | None
	carbon_intensity_source: str | None
	carbon_intensity_region: str | None
	candidates: tuple[ParetoCandidate, ...]
	frontier_candidates: tuple[ParetoCandidate, ...]
	dominated_candidates: tuple[ParetoCandidate, ...]
	best_quality_candidates: tuple[ParetoCandidate, ...]
	lowest_energy_candidates: tuple[ParetoCandidate, ...]
	lowest_carbon_candidates: tuple[ParetoCandidate, ...]


@dataclass(frozen=True)
class ParetoAnalysisResult:
	"""Deterministic Pareto analysis output for research or live selection."""

	eligible_candidates: tuple[ParetoCandidate, ...]
	frontier_candidates: tuple[ParetoCandidate, ...]
	dominated_candidates: tuple[ParetoCandidate, ...]
	excluded_candidates: tuple[ExcludedParetoCandidate, ...]
	eligible_count: int
	excluded_count: int
	provenance_groups: tuple[ParetoProvenanceGroup, ...]
	fidelity_counts: Mapping[str, int]
	primary_fidelity: str
	primary_resource_fraction: float
	quality_tolerance: float
	energy_tolerance: float
	carbon_tolerance: float
	selection_objective: str
	carbon_intensity: Mapping[str, Any] | None

	@property
	def best_quality_candidates(self) -> tuple[ParetoCandidate, ...]:
		"""Return each stratum's best-quality candidates without cross-stratum ranking."""
		return tuple(
			candidate
			for group in self.provenance_groups
			for candidate in group.best_quality_candidates
		)

	@property
	def lowest_energy_candidates(self) -> tuple[ParetoCandidate, ...]:
		"""Return each stratum's lowest-energy candidates without mixing provenance."""
		return tuple(
			candidate
			for group in self.provenance_groups
			for candidate in group.lowest_energy_candidates
		)

	@property
	def lowest_carbon_candidates(self) -> tuple[ParetoCandidate, ...]:
		"""Return each stratum's lowest-carbon candidates without cross-stratum ranking."""
		return tuple(
			candidate
			for group in self.provenance_groups
			for candidate in group.lowest_carbon_candidates
		)


class ParetoSelectionError(RuntimeError):
	"""A contribution run cannot select one valid Pareto candidate."""

	def __init__(self, reason: str) -> None:
		super().__init__(reason)
		self.reason = reason


def _selection_failure_reason(analysis: ParetoAnalysisResult) -> str:
	high_fidelity_exclusions = [
		excluded
		for excluded in analysis.excluded_candidates
		if excluded.candidate.get("fidelity") == PRIMARY_PARETO_FIDELITY
	]
	if high_fidelity_exclusions:
		reasons = [excluded.reason for excluded in high_fidelity_exclusions]
		if any("energy" in reason.lower() for reason in reasons):
			return "high_fidelity_candidates_have_unavailable_or_invalid_energy"
		if any("provenance" in reason.lower() for reason in reasons):
			return "high_fidelity_candidates_have_invalid_energy_provenance"
		if all(
			reason in {
				"trial_failed",
				"trial_pruned",
				"trial_budget_limited",
				"trial_out_of_budget",
				"trial_incomplete",
				"stage_not_completed_within_budget",
			}
			for reason in reasons
		):
			return "all_high_fidelity_candidates_failed_pruned_or_budget_limited"
		return "no_eligible_high_fidelity_energy_candidate"

	all_exclusion_reasons = [
		excluded.reason for excluded in analysis.excluded_candidates
	]
	if all_exclusion_reasons and all(
		reason in {
			"trial_failed",
			"trial_pruned",
			"trial_budget_limited",
			"trial_out_of_budget",
			"trial_incomplete",
			"stage_not_completed_within_budget",
		}
		for reason in all_exclusion_reasons
	):
		return "all_candidates_failed_pruned_or_budget_limited_before_high_fidelity"
	if analysis.fidelity_counts.get(PRIMARY_PARETO_FIDELITY, 0) == 0:
		return "no_high_fidelity_candidate"
	return "no_eligible_high_fidelity_energy_candidate"


def select_pareto_candidate(
	analysis: ParetoAnalysisResult,
	*,
	selection_quality_tolerance: float = SELECTION_QUALITY_TOLERANCE,
) -> ParetoCandidate:
	"""Select a deterministic winner, using carbon tolerance only within a level."""
	selection_quality_tolerance = _validate_tolerance(
		"selection_quality_tolerance",
		selection_quality_tolerance,
	)
	if not analysis.eligible_candidates:
		raise ParetoSelectionError(_selection_failure_reason(analysis))
	if len(analysis.provenance_groups) != 1:
		carbon_provenance = {
			(
				group.carbon_intensity_value,
				group.carbon_intensity_unit,
				group.carbon_intensity_gco2e_per_kwh,
				group.carbon_intensity_source,
				group.carbon_intensity_region,
			)
			for group in analysis.provenance_groups
		}
		reason = "incompatible_energy_provenance"
		if (
			analysis.selection_objective == "carbon"
			and len(carbon_provenance) > 1
		):
			reason = "incompatible_carbon_provenance"
		raise ParetoSelectionError(
			f"{reason}: eligible candidates span "
			"multiple provenance strata"
		)
	frontier = analysis.provenance_groups[0].frontier_candidates
	if not frontier:
		raise ParetoSelectionError("no_pareto_frontier_candidate")
	if analysis.selection_objective == "carbon":
		first_resource = frontier[0].resource
		selection_level = (
			frontier[0].fidelity,
			float(first_resource["allocated"]) / float(first_resource["maximum"]),
		)
		if any(
			(
				candidate.fidelity,
				float(candidate.resource["allocated"])
				/ float(candidate.resource["maximum"]),
			)
			!= selection_level
			for candidate in frontier[1:]
		):
			raise ParetoSelectionError(
				"incompatible_fidelity_resource_level: carbon-aware selection "
				"cannot compare candidates across fidelity/resource levels"
			)
		best_quality = max(candidate.validation_score for candidate in frontier)
		quality_acceptable = [
			candidate
			for candidate in frontier
			if (
				best_quality - candidate.validation_score
				<= selection_quality_tolerance
				or math.isclose(
					best_quality - candidate.validation_score,
					selection_quality_tolerance,
					rel_tol=1e-12,
					abs_tol=1e-15,
				)
			)
		]
		selected = min(
			quality_acceptable,
			key=lambda candidate: (
				candidate.carbon_gco2e,
				-candidate.validation_score,
				candidate.trial_number,
			),
		)
	else:
		selected = min(
			frontier,
			key=lambda candidate: (
				-candidate.validation_score,
				candidate.energy_wh,
				candidate.trial_number,
			),
		)
	if analysis.selection_objective == "carbon" and (
		selected.carbon_status != "calculated"
		or selected.carbon_gco2e is None
		or not math.isfinite(selected.carbon_gco2e)
	):
		raise ParetoSelectionError(
			"candidate_stage_carbon_unavailable_or_invalid: carbon-aware "
			"selection requires finite candidate-stage carbon for every eligible candidate"
		)
	if selected.trial_parameters is None:
		raise ParetoSelectionError("selected_candidate_parameters_missing")
	return selected


def _validate_tolerance(name: str, value: float) -> float:
	if (
		isinstance(value, bool)
		or not isinstance(value, Real)
		or not math.isfinite(float(value))
		or value < 0
	):
		raise ValueError(f"{name} must be a finite non-negative number.")
	return float(value)


def _read(record: Mapping[str, Any], key: str, default: Any = None) -> Any:
	"""Read only explicitly named contract fields, never held-out test values."""
	return record.get(key, default)


def _record_snapshot(
	stage: Mapping[str, Any],
	parent: Mapping[str, Any] | None,
) -> dict[str, Any]:
	parent_record = parent or {}
	snapshot: dict[str, Any] = {}
	for field in (*_CANDIDATE_FIELDS, *_EXECUTION_FIELDS):
		value = _read(stage, field)
		if value is None:
			value = _read(parent_record, field)
		if value is not None:
			snapshot[field] = value
	parameters = _read(parent_record, "params")
	if isinstance(parameters, Mapping):
		snapshot["trial_parameters"] = dict(parameters)
	return snapshot


def _excluded(
	stage: Mapping[str, Any],
	parent: Mapping[str, Any] | None,
	reason: str,
) -> ExcludedParetoCandidate:
	return ExcludedParetoCandidate(
		candidate=_record_snapshot(stage, parent),
		reason=reason,
	)


def _status_reason(status: Any) -> str | None:
	if not isinstance(status, str):
		return None
	normalized = status.strip().lower()
	if normalized in {"failed", "fail"}:
		return "trial_failed"
	if normalized == "pruned":
		return "trial_pruned"
	if normalized == "budget_limited":
		return "trial_budget_limited"
	if normalized in {
		"fit_completed_after_deadline",
		"fit_failed_after_deadline",
		"completed_after_deadline",
	}:
		return "trial_out_of_budget"
	if normalized != "completed":
		return "trial_incomplete"
	return None


def _candidate_from_record(
	record: Mapping[str, Any],
	parameters: Mapping[str, Any] | None,
) -> ParetoCandidate:
	resource = record["resource"]
	return ParetoCandidate(
		trial_number=int(record["trial_number"]),
		model_family=str(record["model_family"]),
		task_type=str(record["task_type"]),
		fidelity=str(record["fidelity"]),
		resource=dict(resource),
		validation_metric=str(record["quality_metric"]),
		validation_score=float(record["validation_score"]),
		data_split_id=str(record["data_split_id"]),
		energy_wh=float(record["energy_wh"]),
		energy_status=str(record["energy_status"]),
		energy_source=str(record["energy_source"]),
		energy_scope=str(record["energy_scope"]),
		energy_method=str(record["energy_method"]),
		measurement_boundary=str(record["measurement_boundary"]),
		energy_measurement_type=str(record["energy_measurement_type"]),
		trial_status="completed",
		budget_status="within_budget",
		trial_parameters=dict(parameters) if parameters is not None else None,
		carbon_record=(
			dict(record["carbon"])
			if isinstance(record.get("carbon"), Mapping)
			else None
		),
	)


def _candidate_sort_key(candidate: ParetoCandidate) -> str:
	return json.dumps(
		{
			"trial_number": candidate.trial_number,
			"model_family": candidate.model_family,
			"task_type": candidate.task_type,
			"fidelity": candidate.fidelity,
			"resource": candidate.resource,
			"validation_metric": candidate.validation_metric,
			"validation_score": candidate.validation_score,
			"data_split_id": candidate.data_split_id,
			"energy_wh": candidate.energy_wh,
			"energy_status": candidate.energy_status,
			"energy_source": candidate.energy_source,
			"energy_scope": candidate.energy_scope,
			"energy_method": candidate.energy_method,
			"measurement_boundary": candidate.measurement_boundary,
			"energy_measurement_type": candidate.energy_measurement_type,
			"carbon_gco2e": candidate.carbon_gco2e,
			"carbon_status": candidate.carbon_status,
			"carbon_intensity_value": candidate.carbon_intensity_value,
			"carbon_intensity_unit": candidate.carbon_intensity_unit,
			"carbon_intensity_source": candidate.carbon_intensity_source,
			"carbon_intensity_region": candidate.carbon_intensity_region,
			"trial_status": candidate.trial_status,
			"budget_status": candidate.budget_status,
			"trial_parameters": candidate.trial_parameters,
		},
		sort_keys=True,
		separators=(",", ":"),
		default=repr,
		allow_nan=True,
	)


def _exclusion_sort_key(exclusion: ExcludedParetoCandidate) -> str:
	return json.dumps(
		{"reason": exclusion.reason, "candidate": exclusion.candidate},
		sort_keys=True,
		separators=(",", ":"),
		default=repr,
		allow_nan=True,
	)


def _is_dominated(
	candidate: ParetoCandidate,
	other: ParetoCandidate,
	quality_tolerance: float,
	emissions_tolerance: float,
	selection_objective: str,
) -> bool:
	quality_not_worse = (
		other.validation_score
		>= candidate.validation_score - quality_tolerance
	)
	candidate_emissions = (
		candidate.carbon_gco2e
		if selection_objective == "carbon"
		else candidate.energy_wh
	)
	other_emissions = (
		other.carbon_gco2e
		if selection_objective == "carbon"
		else other.energy_wh
	)
	if candidate_emissions is None or other_emissions is None:
		return False
	emissions_not_worse = (
		other_emissions <= candidate_emissions + emissions_tolerance
	)
	strictly_better = (
		other.validation_score
		> candidate.validation_score + quality_tolerance
		or other_emissions < candidate_emissions - emissions_tolerance
	)
	return quality_not_worse and emissions_not_worse and strictly_better


def _make_provenance_group(
	candidates: tuple[ParetoCandidate, ...],
	quality_tolerance: float,
	emissions_tolerance: float,
	selection_objective: str,
) -> ParetoProvenanceGroup:
	representative = candidates[0]
	frontier: list[ParetoCandidate] = []
	dominated: list[ParetoCandidate] = []
	for candidate in candidates:
		if any(
			_is_dominated(
				candidate,
				other,
				quality_tolerance,
				emissions_tolerance,
				selection_objective,
			)
			for other in candidates
			if other is not candidate
		):
			dominated.append(candidate)
		else:
			frontier.append(candidate)

	identity = {
		"task_type": representative.task_type,
		"data_split_id": representative.data_split_id,
		"validation_metric": representative.validation_metric,
		"fidelity": representative.fidelity,
		"measurement_boundary": representative.measurement_boundary,
		"energy_measurement_type": representative.energy_measurement_type,
		"energy_source": representative.energy_source,
		"energy_scope": representative.energy_scope,
		"energy_method_key": _energy_method_comparison_key(
			{
				"energy_source": representative.energy_source,
				"energy_method": representative.energy_method,
			}
		),
	}
	if selection_objective == "carbon":
		identity.update(
			{
				"carbon_intensity_value": representative.carbon_intensity_value,
				"carbon_intensity_unit": representative.carbon_intensity_unit,
				"carbon_intensity_gco2e_per_kwh": (
					representative.carbon_intensity_gco2e_per_kwh
				),
				"carbon_intensity_source": representative.carbon_intensity_source,
				"carbon_intensity_region": representative.carbon_intensity_region,
			}
		)
	group_id = hashlib.sha256(
		json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
	).hexdigest()[:16]
	best_score = max(candidate.validation_score for candidate in candidates)
	lowest_energy = min(candidate.energy_wh for candidate in candidates)
	available_carbon = [
		candidate.carbon_gco2e
		for candidate in candidates
		if candidate.carbon_gco2e is not None
	]
	lowest_carbon = min(available_carbon, default=None)
	return ParetoProvenanceGroup(
		group_id=group_id,
		task_type=representative.task_type,
		data_split_id=representative.data_split_id,
		validation_metric=representative.validation_metric,
		fidelity=representative.fidelity,
		measurement_boundary=representative.measurement_boundary,
		energy_measurement_type=representative.energy_measurement_type,
		energy_source=representative.energy_source,
		energy_scope=representative.energy_scope,
		energy_method=representative.energy_method,
		carbon_intensity_value=representative.carbon_intensity_value,
		carbon_intensity_unit=representative.carbon_intensity_unit,
		carbon_intensity_gco2e_per_kwh=(
			representative.carbon_intensity_gco2e_per_kwh
		),
		carbon_intensity_source=representative.carbon_intensity_source,
		carbon_intensity_region=representative.carbon_intensity_region,
		candidates=candidates,
		frontier_candidates=tuple(frontier),
		dominated_candidates=tuple(dominated),
		best_quality_candidates=tuple(
			candidate
			for candidate in candidates
			if candidate.validation_score == best_score
		),
		lowest_energy_candidates=tuple(
			candidate for candidate in candidates if candidate.energy_wh == lowest_energy
		),
		lowest_carbon_candidates=tuple(
			candidate
			for candidate in candidates
			if lowest_carbon is not None
			and candidate.carbon_gco2e == lowest_carbon
		),
	)


def _carbonize_candidate(
	candidate: ParetoCandidate,
	intensity: CarbonIntensity,
) -> ParetoCandidate:
	"""Derive selection carbon only from this candidate's fidelity-stage energy."""
	try:
		carbon = carbon_from_energy_record(
			{
				"energy_wh": candidate.energy_wh,
				"energy_status": candidate.energy_status,
				"energy_source": candidate.energy_source,
				"energy_scope": candidate.energy_scope,
				"energy_method": candidate.energy_method,
			},
			intensity,
			carbon_scope="candidate_fidelity_stage",
		)
	except ValueError as error:
		raise ParetoSelectionError(
			f"candidate_stage_carbon_invalid: {error}"
		) from error
	if carbon.carbon_status != "calculated" or carbon.carbon_gco2e is None:
		raise ParetoSelectionError(
			"candidate_stage_carbon_unavailable: every eligible candidate needs "
			"available candidate-stage energy and configured carbon intensity"
		)
	if not math.isfinite(carbon.carbon_gco2e):
		raise ParetoSelectionError(
			"candidate_stage_carbon_invalid: calculated carbon must be finite"
		)

	recorded = candidate.carbon_record
	if recorded is not None:
		if recorded.get("carbon_status") != "calculated":
			raise ParetoSelectionError(
				"candidate_stage_carbon_unavailable: recorded candidate carbon "
				"is not calculated"
			)
		recorded_value = recorded.get("carbon_gco2e")
		if (
			isinstance(recorded_value, bool)
			or not isinstance(recorded_value, Real)
			or not math.isfinite(float(recorded_value))
		):
			raise ParetoSelectionError(
				"candidate_stage_carbon_invalid: recorded candidate carbon "
				"must be finite"
			)
		expected_provenance = {
			"carbon_scope": "candidate_fidelity_stage",
			"carbon_unit": "gCO2e",
			"carbon_intensity_value": carbon.carbon_intensity_value,
			"carbon_intensity_unit": carbon.carbon_intensity_unit,
			"carbon_intensity_gco2e_per_kwh": (
				carbon.carbon_intensity_gco2e_per_kwh
			),
			"carbon_intensity_source": carbon.carbon_intensity_source,
			"carbon_intensity_region": carbon.carbon_intensity_region,
			"energy_status": candidate.energy_status,
			"energy_source": candidate.energy_source,
			"energy_scope": candidate.energy_scope,
			"energy_method": candidate.energy_method,
		}
		if any(
			recorded.get(key) != expected
			for key, expected in expected_provenance.items()
		):
			raise ParetoSelectionError(
				"incompatible_carbon_provenance: recorded candidate carbon "
				"does not match its energy or configured intensity provenance"
			)
		if not math.isclose(
			float(recorded_value),
			carbon.carbon_gco2e,
			rel_tol=1e-12,
			abs_tol=0.0,
		):
			raise ParetoSelectionError(
				"candidate_stage_carbon_invalid: recorded carbon does not match "
				"candidate-stage energy and configured intensity"
			)

	return replace(
		candidate,
		carbon_gco2e=carbon.carbon_gco2e,
		carbon_status=carbon.carbon_status,
		carbon_unit=carbon.carbon_unit,
		carbon_intensity_value=carbon.carbon_intensity_value,
		carbon_intensity_unit=carbon.carbon_intensity_unit,
		carbon_intensity_gco2e_per_kwh=(
			carbon.carbon_intensity_gco2e_per_kwh
		),
		carbon_intensity_source=carbon.carbon_intensity_source,
		carbon_intensity_region=carbon.carbon_intensity_region,
		carbon_scope=carbon.carbon_scope,
		carbon_calculation_method=carbon.calculation_method,
	)


def _carbon_provenance_key(candidate: ParetoCandidate) -> tuple[Any, ...]:
	return (
		candidate.carbon_unit,
		candidate.carbon_scope,
		candidate.carbon_intensity_value,
		candidate.carbon_intensity_unit,
		candidate.carbon_intensity_gco2e_per_kwh,
		candidate.carbon_intensity_source,
		candidate.carbon_intensity_region,
		candidate.carbon_calculation_method,
	)


def _record_entries(
	records: Iterable[Mapping[str, Any]] | Mapping[str, Any],
) -> tuple[list[tuple[Mapping[str, Any], Mapping[str, Any] | None]], list[Mapping[str, Any]]]:
	"""Flatten trial histories while keeping aggregate FLAML records explicit."""
	trials: list[Mapping[str, Any]] = []
	flaml_records: list[Mapping[str, Any]] = []
	if isinstance(records, Mapping):
		if "optuna_trials" in records:
			value = _read(records, "optuna_trials")
			if isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping)):
				for item in value:
					if isinstance(item, Mapping):
						trials.append(item)
					else:
						trials.append(
							{"_pareto_exclusion_reason": "invalid_trial_record"}
						)
			else:
				trials.append(
					{"_pareto_exclusion_reason": "invalid_trial_collection"}
				)
			flaml = _read(records, "flaml_energy")
			if isinstance(flaml, Mapping):
				flaml_records.append(flaml)
		elif (
			_read(records, "measurement_level") == "aggregate_search"
			or _read(records, "candidate_energy_comparison_eligible") is False
		):
			flaml_records.append(records)
		else:
			trials.append(records)
	else:
		for item in records:
			if isinstance(item, Mapping):
				if (
					_read(item, "measurement_level") == "aggregate_search"
					or _read(item, "candidate_energy_comparison_eligible") is False
				):
					flaml_records.append(item)
				else:
					trials.append(item)
			else:
				trials.append({"_pareto_exclusion_reason": "invalid_trial_record"})

	entries: list[tuple[Mapping[str, Any], Mapping[str, Any] | None]] = []
	for trial in trials:
		stages = _read(trial, "stage_history")
		if stages is None:
			entries.append((trial, None))
			continue
		if isinstance(stages, Iterable) and not isinstance(stages, (str, bytes, Mapping)):
			stage_list = []
			invalid_stage_found = False
			for stage in stages:
				if isinstance(stage, Mapping):
					stage_list.append(stage)
				else:
					invalid_stage_found = True
					entries.append(
						(
							{"_pareto_exclusion_reason": "invalid_stage_record"},
							trial,
						)
					)
			if stage_list:
				entries.extend((stage, trial) for stage in stage_list)
			elif not invalid_stage_found:
				entries.append((trial, None))
			continue
		entries.append((trial, None))
	return entries, flaml_records


def analyze_pareto_candidates(
	records: Iterable[Mapping[str, Any]] | Mapping[str, Any],
	*,
	quality_tolerance: float = 0.0,
	energy_tolerance: float = 0.0,
	selection_objective: str = "energy",
	carbon_intensity: CarbonIntensity | None = None,
	carbon_tolerance: float = 0.0,
) -> ParetoAnalysisResult:
	"""Analyze completed high-fidelity Optuna stages without affecting training.

	Tolerances are absolute, experiment-level methodological parameters. They
	default to exact comparisons and must be predeclared by the experiment
	protocol; promotion/pruning tolerances are not reused here.
	"""
	quality_tolerance = _validate_tolerance(
		"quality_tolerance",
		quality_tolerance,
	)
	energy_tolerance = _validate_tolerance("energy_tolerance", energy_tolerance)
	carbon_tolerance = _validate_tolerance("carbon_tolerance", carbon_tolerance)
	if selection_objective not in {"energy", "carbon"}:
		raise ValueError("selection_objective must be 'energy' or 'carbon'.")
	entries, flaml_records = _record_entries(records)
	eligible: list[ParetoCandidate] = []
	excluded: list[ExcludedParetoCandidate] = []
	fidelity_counts: Counter[str] = Counter()

	for flaml_record in flaml_records:
		excluded.append(
			_excluded(
				flaml_record,
				None,
				"flaml_aggregate_not_candidate_level",
			)
		)

	for stage, parent in entries:
		snapshot = _record_snapshot(stage, parent)
		fidelity = snapshot.get("fidelity")
		fidelity_counts[str(fidelity) if fidelity is not None else "unknown"] += 1
		input_issue = _read(stage, "_pareto_exclusion_reason")
		if input_issue is not None:
			excluded.append(_excluded(stage, parent, str(input_issue)))
			continue
		if parent is None and _read(stage, "stage_history") is not None:
			excluded.append(
				_excluded(stage, parent, "no_fidelity_stage_records")
			)
			continue
		if (
			_read(stage, "measurement_level") == "aggregate_search"
			or _read(stage, "candidate_energy_comparison_eligible") is False
		):
			excluded.append(
				_excluded(stage, parent, "flaml_aggregate_not_candidate_level")
			)
			continue

		status = _read(parent, "status") if parent is not None else None
		if status is None:
			status = _read(stage, "trial_status")
		if status is None:
			status = _read(stage, "status")
		if status is None and parent is not None:
			state = _read(parent, "state")
			status = (
				"completed"
				if state == "COMPLETE"
				else "pruned"
				if state == "PRUNED"
				else "failed"
				if state == "FAIL"
				else None
			)
		status_issue = _status_reason(status)
		if status_issue is not None:
			excluded.append(_excluded(stage, parent, status_issue))
			continue
		if parent is not None:
			state = _read(parent, "state")
			if isinstance(state, str) and state.upper() in {"FAIL", "PRUNED"}:
				excluded.append(
					_excluded(
						stage,
						parent,
						"trial_failed" if state.upper() == "FAIL" else "trial_pruned",
					)
				)
				continue
			if isinstance(state, str) and state.upper() not in {"", "COMPLETE"}:
				excluded.append(_excluded(stage, parent, "trial_incomplete"))
				continue

		if fidelity in {"low", "medium"}:
			excluded.append(
				_excluded(stage, parent, f"not_primary_fidelity:{fidelity}")
			)
			continue

		promotion_decision = snapshot.get("promotion_decision")
		if promotion_decision != "completed_at_high":
			excluded.append(
				_excluded(stage, parent, "high_fidelity_stage_not_completed")
			)
			continue

		budget_status = snapshot.get("budget_status")
		if budget_status != "within_budget" or snapshot.get("deadline_crossed") is True:
			excluded.append(
				_excluded(stage, parent, "stage_not_completed_within_budget")
			)
			continue

		issue = candidate_energy_comparison_issue(snapshot)
		if issue is not None:
			excluded.append(_excluded(stage, parent, issue))
			continue

		expected_metric = (
			"accuracy" if snapshot["task_type"] == "classification" else "r2"
		)
		if snapshot["quality_metric"] != expected_metric:
			excluded.append(
				_excluded(
					stage,
					parent,
					f"validation_metric_mismatch:{expected_metric}",
				)
			)
			continue
		score = snapshot["validation_score"]
		if (
			snapshot["task_type"] == "classification"
			and not 0.0 <= score <= 1.0
		) or (snapshot["task_type"] == "regression" and score > 1.0):
			excluded.append(
				_excluded(stage, parent, "validation_score_out_of_range")
			)
			continue

		resource = snapshot["resource"]
		if resource["allocated"] != resource["maximum"]:
			excluded.append(
				_excluded(stage, parent, "high_fidelity_resource_not_full")
			)
			continue

		parameters = _read(parent, "params") if parent is not None else None
		eligible.append(
			_candidate_from_record(
				snapshot,
				parameters if isinstance(parameters, Mapping) else None,
			)
		)

	intensity_metadata: Mapping[str, Any] | None = None
	if selection_objective == "carbon" and eligible:
		if (
			carbon_intensity is None
			or carbon_intensity.value_gco2e_per_kwh is None
			or not math.isfinite(carbon_intensity.value_gco2e_per_kwh)
			or carbon_intensity.value_gco2e_per_kwh <= 0
		):
			raise ParetoSelectionError(
				"carbon_intensity_required: configure a finite, strictly positive "
				"CARBON_INTENSITY_VALUE and supported CARBON_INTENSITY_UNIT to "
				"enable carbon-aware candidate selection"
			)
		eligible = [
			_carbonize_candidate(candidate, carbon_intensity)
			for candidate in eligible
		]
		intensity_metadata = {
			"value": carbon_intensity.value,
			"unit": carbon_intensity.unit,
			"gco2e_per_kwh": carbon_intensity.value_gco2e_per_kwh,
			"source": carbon_intensity.source,
			"region": carbon_intensity.region,
		}
	eligible.sort(key=_candidate_sort_key)
	groups: list[list[ParetoCandidate]] = []
	for candidate in eligible:
		compatible_group = next(
			(
				group
				for group in groups
				if candidate_energy_records_comparable(
					{
						"task_type": candidate.task_type,
						"fidelity": candidate.fidelity,
						"quality_metric": candidate.validation_metric,
						"data_split_id": candidate.data_split_id,
						"energy_measurement_type": candidate.energy_measurement_type,
						"energy_source": candidate.energy_source,
						"energy_scope": candidate.energy_scope,
						"measurement_boundary": candidate.measurement_boundary,
						"energy_method": candidate.energy_method,
						"energy_status": candidate.energy_status,
						"energy_wh": candidate.energy_wh,
						"trial_number": candidate.trial_number,
						"model_family": candidate.model_family,
						"resource": candidate.resource,
						"validation_score": candidate.validation_score,
					},
					{
						"task_type": group[0].task_type,
						"fidelity": group[0].fidelity,
						"quality_metric": group[0].validation_metric,
						"data_split_id": group[0].data_split_id,
						"energy_measurement_type": group[0].energy_measurement_type,
						"energy_source": group[0].energy_source,
						"energy_scope": group[0].energy_scope,
						"measurement_boundary": group[0].measurement_boundary,
						"energy_method": group[0].energy_method,
						"energy_status": group[0].energy_status,
						"energy_wh": group[0].energy_wh,
						"trial_number": group[0].trial_number,
						"model_family": group[0].model_family,
						"resource": group[0].resource,
						"validation_score": group[0].validation_score,
					},
				)
				and (
					selection_objective != "carbon"
					or _carbon_provenance_key(candidate)
					== _carbon_provenance_key(group[0])
				)
				for group in groups
			),
			None,
		)
		if compatible_group is None:
			groups.append([candidate])
		else:
			compatible_group.append(candidate)

	provenance_groups = tuple(
		sorted(
			(
				_make_provenance_group(
					tuple(sorted(group, key=_candidate_sort_key)),
					quality_tolerance,
					(
						carbon_tolerance
						if selection_objective == "carbon"
						else energy_tolerance
					),
					selection_objective,
				)
				for group in groups
			),
			key=lambda group: group.group_id,
		)
	)
	frontier = tuple(
		sorted(
			(
				candidate
				for group in provenance_groups
				for candidate in group.frontier_candidates
			),
			key=_candidate_sort_key,
		)
	)
	dominated = tuple(
		sorted(
			(
				candidate
				for group in provenance_groups
				for candidate in group.dominated_candidates
			),
			key=_candidate_sort_key,
		)
	)
	excluded.sort(key=_exclusion_sort_key)
	return ParetoAnalysisResult(
		eligible_candidates=tuple(eligible),
		frontier_candidates=frontier,
		dominated_candidates=dominated,
		excluded_candidates=tuple(excluded),
		eligible_count=len(eligible),
		excluded_count=len(excluded),
		provenance_groups=provenance_groups,
		fidelity_counts=dict(sorted(fidelity_counts.items())),
		primary_fidelity=PRIMARY_PARETO_FIDELITY,
		primary_resource_fraction=PRIMARY_PARETO_RESOURCE_FRACTION,
		quality_tolerance=quality_tolerance,
		energy_tolerance=energy_tolerance,
		carbon_tolerance=carbon_tolerance,
		selection_objective=selection_objective,
		carbon_intensity=intensity_metadata,
	)
