"""Tests for train-only fitting of the reusable data preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from automl.preprocessor import DataPreprocessor, PREPROCESSING_FIT_SCOPE


def test_missing_value_imputation_uses_training_statistics_only() -> None:
    """Held-out extremes cannot change the training-fitted mean imputation value."""
    x_train = pd.DataFrame({"numeric": [1.0, np.nan, 3.0]})
    x_validation = pd.DataFrame({"numeric": [1_000_000.0]})
    x_test = pd.DataFrame({"numeric": [1_000_001.0]})

    preprocessor = DataPreprocessor().fit(x_train)
    transformed_train = preprocessor.transform(x_train)
    transformed_validation = preprocessor.transform(x_validation)
    transformed_test = preprocessor.transform(x_test)

    assert preprocessor._numeric_imputer.statistics_[0] == pytest.approx(2.0)
    assert transformed_train["numeric"].notna().all()
    assert transformed_validation["numeric"].iloc[0] > 100_000
    assert transformed_test["numeric"].iloc[0] > 100_000


def test_categorical_imputation_uses_training_mode_only() -> None:
    x_train = pd.DataFrame({"category": ["red", "red", "blue", "green", np.nan]})
    x_held_out = pd.DataFrame({"category": ["yellow", "yellow", "yellow"]})
    preprocessor = DataPreprocessor().fit(x_train)

    transformed_held_out = preprocessor.transform(x_held_out)

    assert preprocessor._categorical_imputer.statistics_[0] == "red"
    assert "category_yellow" not in transformed_held_out.columns
    assert transformed_held_out.loc[0, "category_blue"] == 0
    assert transformed_held_out.loc[0, "category_green"] == 0
    assert transformed_held_out.loc[0, "category_red"] == 0


def test_scaler_statistics_use_training_data_only() -> None:
    """Scaling parameters are learned before validation and test are transformed."""
    x_train = pd.DataFrame({"numeric": [1.0, 2.0, 3.0]})
    x_held_out = pd.DataFrame({"numeric": [1_000_000.0, 1_000_001.0]})
    preprocessor = DataPreprocessor().fit(x_train)

    preprocessor.transform(x_held_out)

    assert preprocessor._scaler.mean_.tolist() == pytest.approx([2.0])
    assert preprocessor._scaler.scale_.tolist() == pytest.approx([np.sqrt(2 / 3)])


def test_unseen_categories_are_not_learned_and_transform_safely() -> None:
    """Unseen held-out levels do not add one-hot features or break transformation."""
    x_train = pd.DataFrame(
        {
            "category": ["red", "blue", "green"],
            "binary": ["yes", "no", "yes"],
        }
    )
    x_held_out = pd.DataFrame(
        {"category": ["held_out"], "binary": ["new_binary_level"]}
    )
    preprocessor = DataPreprocessor().fit(x_train)
    transformed = preprocessor.transform(x_held_out)

    assert "category_held_out" not in transformed.columns
    assert transformed.loc[x_held_out.index[0], "category_blue"] == 0
    assert transformed.loc[x_held_out.index[0], "category_green"] == 0
    assert transformed.loc[x_held_out.index[0], "category_red"] == 0
    assert transformed["binary"].tolist() == [-1.0]


def test_fit_transform_is_consistent_across_train_validation_and_test() -> None:
    """One fitted schema transforms all three splits into aligned numeric columns."""
    x_train = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, np.nan, 4.0],
            "binary": ["yes", "no", "yes", "no"],
            "category": ["red", "blue", "green", "red"],
            "constant": ["same"] * 4,
        }
    )
    x_validation = pd.DataFrame(
        {"numeric": [5.0], "binary": ["unseen"], "category": ["yellow"], "constant": ["same"]}
    )
    x_test = pd.DataFrame(
        {"numeric": [6.0], "binary": ["yes"], "category": ["blue"], "constant": ["same"]}
    )
    preprocessor = DataPreprocessor().fit(x_train)

    transformed_train = preprocessor.transform(x_train)
    transformed_validation = preprocessor.transform(x_validation)
    transformed_test = preprocessor.transform(x_test)

    assert transformed_train.columns.tolist() == transformed_validation.columns.tolist()
    assert transformed_train.columns.tolist() == transformed_test.columns.tolist()
    assert transformed_train.shape == (4, 5)
    assert transformed_validation.shape == (1, 5)
    assert transformed_test.shape == (1, 5)
    assert not transformed_train.isna().any().any()
    assert preprocessor.dataset_summary()["preprocessing_fit_scope"] == PREPROCESSING_FIT_SCOPE
    assert preprocessor.dataset_summary()["removed_constant_columns"] == ["constant"]


def test_target_data_is_rejected_by_preprocessor_fit() -> None:
    """The preprocessor accepts features only and cannot learn from a target."""
    features = pd.DataFrame({"numeric": [1.0, 2.0, 3.0]})
    target = pd.Series([0, 1, 0])

    with pytest.raises(ValueError, match="feature data only"):
        DataPreprocessor().fit(features, target)


def test_transform_requires_same_feature_schema_as_training() -> None:
    preprocessor = DataPreprocessor().fit(pd.DataFrame({"feature": [1.0, 2.0]}))

    with pytest.raises(ValueError, match="Feature columns do not match"):
        preprocessor.transform(pd.DataFrame({"other": [1.0]}))


def test_dataset_summary_requires_fitted_preprocessor() -> None:
    with pytest.raises(ValueError, match="No dataset has been preprocessed"):
        DataPreprocessor().dataset_summary()


def test_empty_and_duplicate_feature_schema_are_rejected() -> None:
    with pytest.raises(ValueError, match="The dataset cannot be empty"):
        DataPreprocessor().fit(pd.DataFrame())
    with pytest.raises(ValueError, match="column names must be unique"):
        DataPreprocessor().fit(pd.DataFrame([[1, 2]], columns=["same", "same"]))
    with pytest.raises(ValueError, match="No varying feature columns"):
        DataPreprocessor().fit(pd.DataFrame({"constant": [1, 1]}))
