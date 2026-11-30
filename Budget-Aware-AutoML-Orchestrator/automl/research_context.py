"""Explicit persistence destinations for one isolated research attempt."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
import threading
from typing import Any, Mapping


_SAFE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_ACTIVE_CONTEXTS: dict[int, object] = {}
_ACTIVE_CONTEXTS_LOCK = threading.Lock()


def validate_research_identifier(value: str, name: str) -> str:
	"""Reject identifiers that could escape their study-specific directory."""
	if (
		not isinstance(value, str)
		or value in {".", ".."}
		or not _SAFE_IDENTIFIER.fullmatch(value)
	):
		raise ValueError(
			f"{name} must contain only letters, digits, dot, underscore, or hyphen"
		)
	return value


@dataclass(frozen=True)
class ResearchExecutionContext:
	"""Persistence and tracking identity for one condition attempt."""

	study_id: str
	condition_id: str
	attempt_id: str
	method: str
	study_output_dir: Path
	condition_output_dir: Path
	tracking_uri: str
	experiment_name: str
	_authorization: object | None = field(
		default=None,
		init=False,
		repr=False,
		compare=False,
	)

	def __post_init__(self) -> None:
		validate_research_identifier(self.study_id, "study_id")
		validate_research_identifier(self.condition_id, "condition_id")
		validate_research_identifier(self.attempt_id, "attempt_id")
		if self.method not in {"baseline", "proposed"}:
			raise ValueError("method must be 'baseline' or 'proposed'")
		study_dir = Path(self.study_output_dir).resolve()
		condition_dir = Path(self.condition_output_dir).resolve()
		try:
			condition_dir.relative_to(study_dir)
		except ValueError as error:
			raise ValueError(
				"condition_output_dir must be inside study_output_dir"
			) from error
		tracking_dir = (condition_dir / "mf").resolve()
		if Path(self.tracking_uri).resolve() != tracking_dir:
			raise ValueError(
				"tracking_uri must identify the attempt's isolated mf directory"
			)
		if not self.experiment_name.strip():
			raise ValueError("experiment_name must be non-empty")
		object.__setattr__(self, "study_output_dir", study_dir)
		object.__setattr__(self, "condition_output_dir", condition_dir)
		object.__setattr__(self, "tracking_uri", str(tracking_dir))

	@property
	def reports_dir(self) -> Path:
		return self.condition_output_dir / "reports"

	def assert_active(self) -> None:
		"""Require the runner's live reservation and journal authorization."""
		with _ACTIVE_CONTEXTS_LOCK:
			if (
				self._authorization is None
				or _ACTIVE_CONTEXTS.get(id(self)) is not self._authorization
			):
				raise RuntimeError(
					"Research execution requires an active reserved and journaled attempt"
				)

	def write_json(self, path: Path, value: Mapping[str, Any]) -> None:
		"""Atomically write a research JSON artifact using runner serialization."""
		self.assert_active()
		from automl.research.runner import serialize_json

		path = Path(path).resolve()
		try:
			path.relative_to(self.condition_output_dir)
		except ValueError as error:
			raise ValueError(
				"Research artifacts must stay inside the reserved attempt directory"
			) from error
		path.parent.mkdir(parents=True, exist_ok=True)
		temporary = path.with_name(f".{path.name}.{self.attempt_id}.tmp")
		try:
			with temporary.open("w", encoding="utf-8", newline="\n") as output:
				output.write(serialize_json(value))
				output.flush()
			temporary.replace(path)
		finally:
			if temporary.exists():
				temporary.unlink()


def _activate_research_context(
	context: ResearchExecutionContext,
	*,
	reservation: Any,
	journal: Any,
	journal_record: Mapping[str, Any],
) -> object:
	"""Authorize only the context for a currently reserved, running attempt."""
	if not isinstance(context, ResearchExecutionContext):
		raise TypeError("context must be a ResearchExecutionContext")
	if not isinstance(journal_record, Mapping):
		raise TypeError("journal_record must be a mapping")
	reservation_assert_active = getattr(reservation, "assert_active", None)
	if not callable(reservation_assert_active):
		raise TypeError("reservation must expose assert_active()")
	reservation_assert_active()
	try:
		reserved_study_dir = Path(reservation.output_dir).resolve()
		journal_study_dir = Path(journal.study_dir).resolve()
	except (AttributeError, TypeError) as error:
		raise TypeError("reservation and journal must identify their study") from error
	if (
		reservation.study_id != context.study_id
		or reserved_study_dir != context.study_output_dir
		or journal_study_dir != context.study_output_dir
	):
		raise RuntimeError(
			"Research context does not match the active reservation and journal"
		)
	assert_running_attempt = getattr(journal, "assert_running_attempt", None)
	if not callable(assert_running_attempt):
		raise TypeError("journal must expose assert_running_attempt()")
	assert_running_attempt(journal_record)
	if (
		journal_record.get("study_id") != context.study_id
		or journal_record.get("condition_id") != context.condition_id
		or journal_record.get("attempt_id") != context.attempt_id
		or journal_record.get("method") != context.method
	):
		raise RuntimeError(
			"Research context does not match its journaled attempt"
		)
	attempt_output = journal_record.get("attempt_output")
	if not isinstance(attempt_output, str):
		raise RuntimeError("Journaled attempt has no output directory")
	attempt_relative_path = Path(attempt_output)
	if attempt_relative_path.is_absolute() or ".." in attempt_relative_path.parts:
		raise RuntimeError("Journaled attempt output path is invalid")
	if (
		(context.study_output_dir / attempt_relative_path).resolve()
		!= context.condition_output_dir
	):
		raise RuntimeError(
			"Research context output path does not match its journaled attempt"
		)
	with _ACTIVE_CONTEXTS_LOCK:
		if id(context) in _ACTIVE_CONTEXTS:
			raise RuntimeError("Research execution context is already active")
		token = object()
		object.__setattr__(context, "_authorization", token)
		_ACTIVE_CONTEXTS[id(context)] = token
		return token


def _deactivate_research_context(
	context: ResearchExecutionContext,
	authorization: object,
) -> None:
	"""Revoke only the exact context activation returned by the runner."""
	if not isinstance(context, ResearchExecutionContext):
		raise TypeError("context must be a ResearchExecutionContext")
	with _ACTIVE_CONTEXTS_LOCK:
		if (
			_ACTIVE_CONTEXTS.get(id(context)) is not authorization
			or context._authorization is not authorization
		):
			raise RuntimeError(
				"Research execution authorization does not belong to this context"
			)
		_ACTIVE_CONTEXTS.pop(id(context))
		object.__setattr__(context, "_authorization", None)
