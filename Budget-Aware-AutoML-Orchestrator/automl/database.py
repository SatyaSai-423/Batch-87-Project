"""MySQL-backed persistence for application experiment history."""

from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from typing import Any, Mapping

from sqlalchemy import Float, Integer, String, create_engine, inspect, select
from sqlalchemy.engine import Engine, URL, make_url
from sqlalchemy.exc import ArgumentError, IntegrityError, SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from dotenv import load_dotenv

from automl.research_context import ResearchExecutionContext

load_dotenv()

LEGACY_OPTUNA_COLUMNS = frozenset(
	{
		"optuna_enabled",
		"optuna_model_family",
		"optuna_model_name",
		"optuna_status",
		"optuna_best_score",
		"optuna_best_params",
		"optuna_n_trials",
		"optuna_completed_trials",
		"optuna_pruned_trials",
		"optuna_failed_trials",
		"optuna_time",
		"optuna_best_trial",
		"optuna_trials",
	}
)
LEGACY_HISTORY_COLUMNS = frozenset(
	{"search_time", "flaml_selection_score", "final_training_time"}
)
LEGACY_DATABASE_COLUMNS = LEGACY_OPTUNA_COLUMNS | LEGACY_HISTORY_COLUMNS
RECOVERABLE_HISTORY_COLUMNS = frozenset(
	{
		"cpu",
		"ram",
		"metric_used",
		"train_samples",
		"validation_samples",
		"test_samples",
		"random_seed",
	}
)


class DatabaseConfigurationError(RuntimeError):
	"""Raised when database settings are missing or invalid."""


class DatabasePersistenceError(RuntimeError):
	"""Raised when the application cannot persist or read history."""


class Base(DeclarativeBase):
	"""SQLAlchemy metadata base for application tables."""


class Experiment(Base):
	"""A single experiment history row."""

	__tablename__ = "experiments"

	id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
	experiment_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
	dataset_name: Mapped[str] = mapped_column(String(255), nullable=False)
	task_type: Mapped[str] = mapped_column(String(32), nullable=False)
	best_model: Mapped[str] = mapped_column(String(255), nullable=False)
	score: Mapped[float] = mapped_column(Float, nullable=False)
	training_time: Mapped[float] = mapped_column(Float, nullable=False)
	cpu: Mapped[float | None] = mapped_column(Float)
	ram: Mapped[float | None] = mapped_column(Float)
	timestamp: Mapped[str] = mapped_column(String(40), nullable=False)
	target_column: Mapped[str | None] = mapped_column(String(255))
	metric_used: Mapped[str | None] = mapped_column(String(32))
	time_budget: Mapped[int | None] = mapped_column(Integer)
	train_samples: Mapped[int | None] = mapped_column(Integer)
	validation_samples: Mapped[int | None] = mapped_column(Integer)
	test_samples: Mapped[int | None] = mapped_column(Integer)
	random_seed: Mapped[int | None] = mapped_column(Integer)


def database_url_from_environment() -> URL:
	"""Build and validate the database URL from environment variables."""
	database_url = os.getenv("DATABASE_URL", "").strip()
	if database_url:
		try:
			url = make_url(database_url)
		except ArgumentError as error:
			raise DatabaseConfigurationError("DATABASE_URL is not a valid SQLAlchemy URL.") from error

		if url.drivername == "mysql":
			url = url.set(drivername="mysql+pymysql")
		if url.drivername not in {"mysql+pymysql", "sqlite"}:
			raise DatabaseConfigurationError(
				"DATABASE_URL must use MySQL with PyMySQL or SQLite for tests."
			)
		if url.drivername == "mysql+pymysql" and (not url.host or not url.database or not url.username):
			raise DatabaseConfigurationError(
				"DATABASE_URL for MySQL must include a host, database, and username."
			)
		return url

	required = ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE")
	missing = [name for name in required if not os.getenv(name, "").strip()]
	if missing:
		raise DatabaseConfigurationError(
			"Configure DATABASE_URL or set MYSQL_HOST, MYSQL_USER, and MYSQL_DATABASE. "
			f"Missing: {', '.join(missing)}."
		)

	raw_port = os.getenv("MYSQL_PORT", "3306").strip()
	try:
		port = int(raw_port)
	except ValueError as error:
		raise DatabaseConfigurationError("MYSQL_PORT must be an integer from 1 to 65535.") from error
	if not 1 <= port <= 65535:
		raise DatabaseConfigurationError("MYSQL_PORT must be an integer from 1 to 65535.")

	return URL.create(
		"mysql+pymysql",
		username=os.environ["MYSQL_USER"],
		password=os.getenv("MYSQL_PASSWORD", ""),
		host=os.environ["MYSQL_HOST"],
		port=port,
		database=os.environ["MYSQL_DATABASE"],
	)


@lru_cache(maxsize=8)
def _engine_for_url(url: URL) -> Engine:
	"""Return a pooled, connection-checked engine for the configured URL."""
	connect_args = {"connect_timeout": 5} if url.drivername == "mysql+pymysql" else {}
	return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def get_engine() -> Engine:
	"""Return the cached engine for the current database configuration."""
	return _engine_for_url(database_url_from_environment())


def initialize_database() -> None:
	"""Create the application tables when they do not yet exist."""
	engine = get_engine()
	try:
		Base.metadata.create_all(engine)
		_ensure_recoverable_history_columns(engine)
		_remove_legacy_database_columns(engine)
	except DatabaseConfigurationError:
		raise
	except DatabasePersistenceError:
		raise
	except SQLAlchemyError as error:
		raise DatabasePersistenceError(
			"Could not initialize the experiment database; verify the MySQL service and settings."
		) from error


def _ensure_recoverable_history_columns(engine: Engine) -> None:
	"""Restore history columns absent from a previously over-aggressive cleanup."""
	if engine.dialect.name not in {"mysql", "sqlite"}:
		raise DatabasePersistenceError(
			"History column recovery is supported only for MySQL and SQLite."
		)
	existing_columns = {
		column["name"] for column in inspect(engine).get_columns(Experiment.__tablename__)
	}
	missing_columns = RECOVERABLE_HISTORY_COLUMNS - existing_columns
	if not missing_columns:
		return
	preparer = engine.dialect.identifier_preparer
	table_name = preparer.quote(Experiment.__tablename__)
	declared_columns = {
		column.name: column for column in Experiment.__table__.columns
	}
	with engine.begin() as connection:
		for name in sorted(missing_columns):
			column = declared_columns[name]
			column_name = preparer.quote(name)
			column_type = column.type.compile(dialect=engine.dialect)
			connection.exec_driver_sql(
				f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}"
			)


def _remove_legacy_database_columns(engine: Engine) -> None:
	"""Remove obsolete optimizer and detailed score/time columns in place."""
	existing_columns = {
		column["name"] for column in inspect(engine).get_columns(Experiment.__tablename__)
	}
	legacy_columns = sorted(LEGACY_DATABASE_COLUMNS & existing_columns)
	if not legacy_columns:
		return

	if engine.dialect.name not in {"mysql", "sqlite"}:
		raise DatabasePersistenceError(
			"Removing legacy Optuna history columns is supported only for MySQL and SQLite."
		)

	preparer = engine.dialect.identifier_preparer
	table_name = preparer.quote(Experiment.__tablename__)
	with engine.begin() as connection:
		for name in legacy_columns:
			column_name = preparer.quote(name)
			connection.exec_driver_sql(
				f"ALTER TABLE {table_name} DROP COLUMN {column_name}"
			)


def _as_timestamp(value: Any) -> str:
	if isinstance(value, datetime):
		return value.isoformat()
	elif isinstance(value, str):
		datetime.fromisoformat(value.replace("Z", "+00:00"))
		return value
	else:
		raise ValueError("timestamp must be a datetime or ISO-8601 string")


def _experiment_from_record(record: Mapping[str, Any]) -> Experiment:
	try:
		experiment_id = str(_first_present(record, "experiment_id"))
		dataset_name = _first_present(record, "dataset_name", "dataset")
		task_type = str(_first_present(record, "task_type"))
		best_model = _first_present(record, "best_model_name", "best_model", "model")
		cpu = record.get("cpu_usage", record.get("cpu"))
		ram = record.get("ram_usage", record.get("ram"))
		if not experiment_id.strip():
			raise ValueError("experiment_id cannot be empty")
		if task_type not in {"classification", "regression"}:
			raise ValueError("task_type must be classification or regression")
		return Experiment(
			experiment_id=experiment_id,
			dataset_name=str(dataset_name),
			task_type=task_type,
			best_model=str(best_model),
			score=float(record["score"]),
			training_time=float(record["training_time"]),
			cpu=_optional_float(cpu),
			ram=_optional_float(ram),
			timestamp=_as_timestamp(record["timestamp"]),
			target_column=record.get("target_column"),
			metric_used=record.get("metric_used"),
			time_budget=_optional_int(record.get("time_budget")),
			train_samples=_optional_int(record.get("train_samples")),
			validation_samples=_optional_int(record.get("validation_samples")),
			test_samples=_optional_int(record.get("test_samples")),
			random_seed=_optional_int(record.get("random_seed")),
		)
	except (KeyError, TypeError, ValueError) as error:
		raise ValueError(f"Invalid experiment history record: {error}") from error


def _first_present(record: Mapping[str, Any], *keys: str) -> Any:
	for key in keys:
		if key in record and record[key] is not None:
			return record[key]
	raise KeyError(keys[0])


def _optional_int(value: Any) -> int | None:
	if value is None or value == "":
		return None
	return int(value)


def _optional_float(value: Any) -> float | None:
	if value is None or value == "":
		return None
	return float(value)


def save_experiment(
	record: Mapping[str, Any],
	*,
	research_context: ResearchExecutionContext | None = None,
) -> bool:
	"""Insert an experiment, returning False when its ID already exists."""
	if research_context is not None:
		raise ValueError(
			"Research attempts must not be inserted into application history"
		)
	experiment = _experiment_from_record(record)
	engine = get_engine()
	try:
		initialize_database()
		with Session(engine) as session, session.begin():
			if session.scalar(
				select(Experiment.id).where(Experiment.experiment_id == experiment.experiment_id)
			) is not None:
				return False
			session.add(experiment)
			session.flush()
		return True
	except IntegrityError as error:
		try:
			with Session(engine) as session:
				exists = session.scalar(
					select(Experiment.id).where(Experiment.experiment_id == experiment.experiment_id)
				)
		except SQLAlchemyError as lookup_error:
			raise DatabasePersistenceError(
				"Could not verify whether the experiment history record was already saved."
			) from lookup_error
		if exists is not None:
			return False
		raise DatabasePersistenceError(
			"Could not save the experiment history record due to a database constraint."
		) from error
	except DatabaseConfigurationError:
		raise
	except SQLAlchemyError as error:
		raise DatabasePersistenceError(
			"Could not save experiment history; verify the MySQL service and settings."
		) from error


def list_experiments() -> list[dict[str, Any]]:
	"""Return application-history records from the database."""
	engine = get_engine()
	try:
		initialize_database()
		with Session(engine) as session:
			experiments = session.scalars(
				select(Experiment).order_by(Experiment.id.asc())
			).all()
		return [_history_record(experiment) for experiment in experiments]
	except DatabaseConfigurationError:
		raise
	except SQLAlchemyError as error:
		raise DatabasePersistenceError(
			"Could not read experiment history; verify the MySQL service and settings."
		) from error


def next_experiment_id(
	*,
	research_context: ResearchExecutionContext | None = None,
) -> str:
	"""Generate the next sequential ID using persisted application history."""
	if research_context is not None:
		raise ValueError(
			"Research attempts must use their condition and attempt identifiers"
		)
	experiment_ids = (
		record["experiment_id"] for record in list_experiments()
	)
	last_number = 0
	for experiment_id in experiment_ids:
		prefix, separator, suffix = str(experiment_id).partition("-")
		if prefix != "EXP" or not separator:
			continue
		try:
			last_number = max(last_number, int(suffix))
		except ValueError:
			continue
	return f"EXP-{last_number + 1:04d}"


def _history_record(experiment: Experiment) -> dict[str, Any]:
	return {
		"id": experiment.id,
		"experiment_id": experiment.experiment_id,
		"dataset_name": experiment.dataset_name,
		"task_type": experiment.task_type,
		"best_model": experiment.best_model,
		"score": experiment.score,
		"training_time": experiment.training_time,
		"cpu": experiment.cpu,
		"ram": experiment.ram,
		"timestamp": experiment.timestamp,
		"target_column": experiment.target_column,
		"metric_used": experiment.metric_used,
		"time_budget": experiment.time_budget,
		"train_samples": experiment.train_samples,
		"validation_samples": experiment.validation_samples,
		"test_samples": experiment.test_samples,
		"random_seed": experiment.random_seed,
	}
