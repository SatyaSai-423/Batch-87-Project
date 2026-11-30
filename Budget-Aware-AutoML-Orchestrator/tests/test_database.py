"""Tests for SQLAlchemy-backed experiment history and CSV migration."""

from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import inspect
from sqlalchemy.engine import URL
from sqlalchemy import text

from automl import database
from automl.migrate_history import migrate_history


@pytest.fixture
def sqlite_database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	path = tmp_path / "experiments.db"
	monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path.as_posix()}")
	for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE", "MYSQL_PASSWORD", "MYSQL_PORT"):
		monkeypatch.delenv(name, raising=False)
	database.initialize_database()
	return path


def _record(experiment_id: str = "EXP-0001") -> dict[str, object]:
	return {
		"experiment_id": experiment_id,
		"timestamp": "2026-09-19T12:00:00+05:30",
		"dataset_name": "iris",
		"target_column": "target",
		"task_type": "classification",
		"best_model_name": "classifier",
		"score": 0.95,
		"search_time": 1.5,
		"training_time": 2.0,
		"cpu_usage": 20.0,
		"ram_usage": 40.0,
		"train_samples": 80,
		"validation_samples": 10,
		"test_samples": 10,
		"random_seed": 42,
		"time_budget": 30,
		"metric_used": "accuracy",
	}


def test_experiment_save_is_idempotent_and_history_is_compatible(sqlite_database: Path) -> None:
	assert database.save_experiment(_record())
	assert not database.save_experiment(_record())

	history = database.list_experiments()

	assert len(history) == 1
	assert history[0]["experiment_id"] == "EXP-0001"
	assert history[0]["dataset_name"] == "iris"
	assert history[0]["best_model"] == "classifier"
	assert history[0]["cpu"] == 20.0
	assert history[0]["ram"] == 40.0
	assert history[0]["target_column"] == "target"
	assert history[0]["metric_used"] == "accuracy"
	assert history[0]["score"] == pytest.approx(0.95)
	assert history[0]["training_time"] == pytest.approx(2.0)
	assert history[0]["time_budget"] == 30
	assert history[0]["train_samples"] == 80
	assert history[0]["validation_samples"] == 10
	assert history[0]["test_samples"] == 10
	assert history[0]["random_seed"] == 42
	assert not {
		"search_time",
		"flaml_selection_score",
		"final_training_time",
	}.intersection(history[0])
	assert not {"dataset", "model", "best_model_name", "cpu_usage", "ram_usage"}.intersection(
		history[0]
	)


def test_next_experiment_id_uses_persisted_history(sqlite_database: Path) -> None:
	database.save_experiment(_record("EXP-0068"))

	assert database.next_experiment_id() == "EXP-0069"


def test_database_url_requires_configuration(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.delenv("DATABASE_URL", raising=False)
	for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE"):
		monkeypatch.delenv(name, raising=False)

	with pytest.raises(database.DatabaseConfigurationError, match="MYSQL_HOST"):
		database.database_url_from_environment()


def test_database_url_builds_pymysql_url_from_mysql_environment(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.delenv("DATABASE_URL", raising=False)
	monkeypatch.setenv("MYSQL_HOST", "127.0.0.1")
	monkeypatch.setenv("MYSQL_PORT", "3307")
	monkeypatch.setenv("MYSQL_USER", "automl")
	monkeypatch.setenv("MYSQL_PASSWORD", "not-a-real-secret")
	monkeypatch.setenv("MYSQL_DATABASE", "budget_aware_automl")

	url = database.database_url_from_environment()

	assert isinstance(url, URL)
	assert url.drivername == "mysql+pymysql"
	assert url.port == 3307
	assert url.database == "budget_aware_automl"
	assert "not-a-real-secret" not in url.render_as_string(hide_password=True)


def test_csv_migration_is_idempotent_and_preserves_source(
	tmp_path: Path,
	sqlite_database: Path,
) -> None:
	csv_path = tmp_path / "history.csv"
	first = _record("EXP-0001")
	legacy = {**_record("EXP-0002"), "search_time": None}
	duplicate = {**_record("EXP-0001"), "dataset_name": "duplicate"}
	third = {**_record("EXP-0003"), "task_type": "regression", "metric_used": "r2"}
	pd.DataFrame([first, legacy, duplicate, third]).to_csv(csv_path, index=False)
	source_bytes = csv_path.read_bytes()

	assert migrate_history(csv_path) == (3, 1)
	assert migrate_history(csv_path) == (0, 4)
	assert csv_path.read_bytes() == source_bytes
	history = database.list_experiments()
	assert [row["experiment_id"] for row in history] == [
		"EXP-0001",
		"EXP-0002",
		"EXP-0003",
	]
	assert "search_time" not in history[1]
	assert history[1]["training_time"] == pytest.approx(2.0)


def test_detailed_score_and_time_columns_are_not_in_schema_or_model(
	sqlite_database: Path,
) -> None:
	columns = {
		column["name"] for column in inspect(database.get_engine()).get_columns("experiments")
	}
	attributes = set(database.Experiment.__mapper__.attrs.keys())
	removed_fields = {
		"search_time",
		"flaml_selection_score",
		"final_training_time",
	}

	assert not removed_fields.intersection(columns)
	assert not removed_fields.intersection(attributes)


def test_optuna_values_are_not_saved_or_returned_in_history(sqlite_database: Path) -> None:
	record = {
		**_record("EXP-OPTUNA"),
		"search_time": "not a database value",
		"flaml_selection_score": 0.88,
		"final_training_time": "not a database value",
		"optuna_enabled": True,
		"optuna_model_family": "lightgbm",
		"optuna_status": "completed",
		"optuna_best_score": 0.94,
		"optuna_best_params": "not a valid database value",
		"optuna_n_trials": 4,
		"optuna_completed_trials": 3,
		"optuna_pruned_trials": 0,
		"optuna_failed_trials": 1,
		"optuna_time": 1.25,
		"optuna_best_trial": 2,
	}

	assert not LEGACY_FIELDS.intersection(database.Experiment.__mapper__.attrs.keys())
	assert database.save_experiment(record)
	history_record = database.list_experiments()[0]

	assert history_record["experiment_id"] == "EXP-OPTUNA"
	assert history_record["score"] == pytest.approx(0.95)
	assert history_record["training_time"] == pytest.approx(2.0)
	assert history_record["cpu"] == 20.0
	assert history_record["ram"] == 40.0
	assert not {"search_time", "flaml_selection_score", "final_training_time"}.intersection(
		history_record
	)
	assert not any(key.startswith("optuna_") for key in history_record)


LEGACY_FIELDS = database.LEGACY_DATABASE_COLUMNS


def test_optuna_schema_cleanup_is_idempotent_and_preserves_legacy_rows(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "legacy.db"
	monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path.as_posix()}")
	for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE", "MYSQL_PASSWORD", "MYSQL_PORT"):
		monkeypatch.delenv(name, raising=False)
	engine = database.get_engine()
	with engine.begin() as connection:
		connection.exec_driver_sql(
			"""
			CREATE TABLE experiments (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				experiment_id VARCHAR(64) NOT NULL,
				dataset_name VARCHAR(255) NOT NULL,
				task_type VARCHAR(32) NOT NULL,
				best_model VARCHAR(255) NOT NULL,
				score FLOAT NOT NULL,
				search_time FLOAT NULL,
				training_time FLOAT NOT NULL,
				cpu FLOAT NOT NULL,
				ram FLOAT NOT NULL,
				timestamp VARCHAR(40) NOT NULL,
				target_column VARCHAR(255),
				metric_used VARCHAR(32),
				time_budget INTEGER,
				train_samples INTEGER,
				validation_samples INTEGER,
				test_samples INTEGER,
				random_seed INTEGER,
				optuna_enabled BOOLEAN,
				optuna_status VARCHAR(40),
				optuna_best_params TEXT,
				optuna_trials TEXT,
				flaml_selection_score FLOAT,
				final_training_time FLOAT
			)
			"""
		)
		connection.execute(
			text(
				"""
				INSERT INTO experiments (
					experiment_id, dataset_name, task_type, best_model, score,
					search_time, training_time, cpu, ram, timestamp, target_column,
					metric_used, time_budget, train_samples, validation_samples,
					test_samples, random_seed
				) VALUES (
					:experiment_id, 'iris', 'classification', 'classifier', 0.95,
					1.5, 2.0, 20.0, 40.0, '2026-09-19T12:00:00+05:30',
					'target', 'accuracy', 30, 80, 10, 10, 42
				)
				"""
			),
			[
				{"experiment_id": f"EXP-{index:04d}"}
				for index in range(1, 57)
			],
		)

	database.initialize_database()
	database.initialize_database()
	history = database.list_experiments()
	columns = {
		column["name"]
		for column in inspect(engine).get_columns("experiments")
	}

	assert len(history) == 56
	assert history[0]["experiment_id"] == "EXP-0001"
	assert history[-1]["experiment_id"] == "EXP-0056"
	assert len({row["experiment_id"] for row in history}) == 56
	assert not columns.intersection(LEGACY_FIELDS)
	assert history[0]["dataset_name"] == "iris"
	assert history[0]["score"] == pytest.approx(0.95)
	assert history[0]["training_time"] == pytest.approx(2.0)
	assert history[0]["random_seed"] == 42


def test_missing_core_history_columns_are_restored_without_fabricating_values(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	path = tmp_path / "incomplete.db"
	monkeypatch.setenv("DATABASE_URL", f"sqlite:///{path.as_posix()}")
	for name in ("MYSQL_HOST", "MYSQL_USER", "MYSQL_DATABASE", "MYSQL_PASSWORD", "MYSQL_PORT"):
		monkeypatch.delenv(name, raising=False)
	engine = database.get_engine()
	with engine.begin() as connection:
		connection.exec_driver_sql(
			"""
			CREATE TABLE experiments (
				id INTEGER PRIMARY KEY AUTOINCREMENT,
				experiment_id VARCHAR(64) NOT NULL,
				dataset_name VARCHAR(255) NOT NULL,
				task_type VARCHAR(32) NOT NULL,
				best_model VARCHAR(255) NOT NULL,
				score FLOAT NOT NULL,
				training_time FLOAT NOT NULL,
				timestamp VARCHAR(40) NOT NULL,
				target_column VARCHAR(255),
				time_budget INTEGER
			)
			"""
		)
		connection.execute(
			text(
				"""
				INSERT INTO experiments (
					experiment_id, dataset_name, task_type, best_model, score,
					training_time, timestamp, target_column, time_budget
				) VALUES (
					'EXP-RESTORE', 'iris', 'classification', 'classifier', 0.95,
					2.0, '2026-09-19T12:00:00+05:30', 'target', 30
				)
				"""
			)
		)

	database.initialize_database()
	database.initialize_database()
	history = database.list_experiments()
	columns = {
		column["name"] for column in inspect(engine).get_columns("experiments")
	}

	assert len(history) == 1
	assert history[0]["experiment_id"] == "EXP-RESTORE"
	assert history[0]["score"] == pytest.approx(0.95)
	assert history[0]["training_time"] == pytest.approx(2.0)
	assert history[0]["cpu"] is None
	assert history[0]["ram"] is None
	assert history[0]["metric_used"] is None
	assert history[0]["train_samples"] is None
	assert history[0]["validation_samples"] is None
	assert history[0]["test_samples"] is None
	assert history[0]["random_seed"] is None
	assert database.RECOVERABLE_HISTORY_COLUMNS.issubset(columns)
