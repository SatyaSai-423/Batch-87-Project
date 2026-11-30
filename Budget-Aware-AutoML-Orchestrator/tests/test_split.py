"""Tests for dataset splitting behavior."""

from pathlib import Path

import pandas as pd

from automl.trainer import AutoMLTrainer


def _ensure_iris_dataset() -> None:
    """Create the expected dataset location used by the existing split tests."""
    project_root = Path(__file__).resolve().parents[1]
    source = project_root / "Dataset Downloaded" / "iris.csv"
    destination = project_root / "datasets" / "iris.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.exists() and not destination.exists():
        destination.write_bytes(source.read_bytes())


_ensure_iris_dataset()


def _create_trainer() -> AutoMLTrainer:
	"""Create a trainer using the project Iris dataset."""
	data = pd.read_csv("datasets/iris.csv")
	return AutoMLTrainer(data, target_column="target", dataset_name="iris")


def test_train_split_is_80_percent() -> None:
	"""The training split contains 80 percent of the samples."""
	trainer = _create_trainer()
	x_train, _, _, y_train, _, _ = trainer._split_data()

	assert len(x_train) == 120
	assert len(y_train) == 120


def test_validation_split_is_10_percent() -> None:
	"""The validation split contains 10 percent of the samples."""
	trainer = _create_trainer()
	_, x_validation, _, _, y_validation, _ = trainer._split_data()

	assert len(x_validation) == 15
	assert len(y_validation) == 15


def test_test_split_is_10_percent() -> None:
	"""The test split contains 10 percent of the samples."""
	trainer = _create_trainer()
	_, _, x_test, _, _, y_test = trainer._split_data()

	assert len(x_test) == 15
	assert len(y_test) == 15


def test_total_samples_remain_unchanged() -> None:
	"""All original samples are present across the three splits."""
	trainer = _create_trainer()
	x_train, x_validation, x_test, y_train, y_validation, y_test = trainer._split_data()

	assert len(x_train) + len(x_validation) + len(x_test) == len(trainer.data)
	assert len(y_train) + len(y_validation) + len(y_test) == len(trainer.data)


def test_regression_split_keeps_expected_shape() -> None:
	"""Regression targets are split without changing the 80/10/10 ratio."""
	data = pd.DataFrame({"feature": range(20), "target": [value * 0.5 for value in range(20)]})
	trainer = AutoMLTrainer(data, target_column="target")

	x_train, x_validation, x_test, y_train, y_validation, y_test = trainer._split_data()

	assert [len(x_train), len(x_validation), len(x_test)] == [16, 2, 2]
	assert [len(y_train), len(y_validation), len(y_test)] == [16, 2, 2]


def test_classification_split_keeps_both_classes_present() -> None:
	"""Classification splitting preserves both target classes across the validation split."""
	data = pd.DataFrame({"feature": range(100), "target": [0, 1] * 50})
	trainer = AutoMLTrainer(data, target_column="target")

	_, x_validation, _, _, y_validation, _ = trainer._split_data()

	assert set(y_validation.unique()) == {0, 1}
	assert len(x_validation) == 10


def test_split_ratio_matches_80_10_10_rule() -> None:
	"""The overall split still matches a 80/10/10 train/validation/test distribution."""
	trainer = _create_trainer()
	x_train, x_validation, x_test, _, _, _ = trainer._split_data()

	assert len(x_train) / len(trainer.data) == 0.8
	assert len(x_validation) / len(trainer.data) == 0.1
	assert len(x_test) / len(trainer.data) == 0.1
