"""Reusable train-fitted tabular preprocessing for BudgetAwareAutoML."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PREPROCESSING_FIT_SCOPE = "train_only"


class DataPreprocessor(BaseEstimator, TransformerMixin):
    """Fit feature transformations on training data and reuse them unchanged."""

    def __init__(self) -> None:
        self._metadata: dict[str, Any] = {}
        self._feature_columns: list[str] = []
        self._numeric_columns: list[str] = []
        self._binary_columns: list[str] = []
        self._multi_category_columns: list[str] = []
        self._constant_columns: list[str] = []
        self._category_maps: dict[str, dict[str, int]] = {}
        self._binary_imputers: dict[str, SimpleImputer] = {}
        self._numeric_imputer: SimpleImputer | None = None
        self._scaler: StandardScaler | None = None
        self._one_hot_encoder: OneHotEncoder | None = None
        self._encoded_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: Any = None) -> DataPreprocessor:
        """Learn imputation, encoding, and scaling parameters from X only."""
        self._validate_dataframe(X)
        if y is not None:
            raise ValueError("DataPreprocessor.fit accepts feature data only; omit y.")

        self._feature_columns = X.columns.tolist()
        self._constant_columns = [
            column
            for column in self._feature_columns
            if X[column].nunique(dropna=True) <= 1
        ]
        features = X.drop(columns=self._constant_columns)
        if features.empty:
            raise ValueError("No varying feature columns are available for preprocessing.")
        self._numeric_columns = features.select_dtypes(include="number").columns.tolist()
        self._binary_columns = []
        self._multi_category_columns = []
        self._category_maps = {}
        self._binary_imputers = {}
        self._numeric_imputer = None
        self._scaler = None
        self._one_hot_encoder = None
        self._encoded_names = []

        categorical_columns = features.select_dtypes(exclude="number").columns.tolist()
        for column in categorical_columns:
            values = self._categorical_series(features[column])
            categories = sorted(values.dropna().unique().tolist())
            if len(categories) == 2:
                self._binary_columns.append(column)
                self._category_maps[column] = {
                    category: index for index, category in enumerate(categories)
                }
                imputer = SimpleImputer(strategy="most_frequent")
                imputer.fit(values.to_frame())
                self._binary_imputers[column] = imputer
            elif len(categories) > 2:
                self._multi_category_columns.append(column)
            else:
                raise ValueError(f"Categorical column has no usable values: {column}")

        if self._numeric_columns:
            self._numeric_imputer = SimpleImputer(strategy="mean")
            imputed_numeric = self._numeric_imputer.fit_transform(
                features[self._numeric_columns]
            )
            self._scaler = StandardScaler().fit(imputed_numeric)

        if self._multi_category_columns:
            categorical_values = self._categorical_frame(
                features,
                self._multi_category_columns,
            )
            categorical_imputer = SimpleImputer(strategy="most_frequent")
            imputed_categorical = categorical_imputer.fit_transform(categorical_values)
            self._one_hot_encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=float,
            ).fit(imputed_categorical)
            self._categorical_imputer = categorical_imputer
            self._encoded_names = [
                re.sub(r"[^0-9A-Za-z_]+", "_", name).strip("_")
                for name in self._one_hot_encoder.get_feature_names_out(
                    self._multi_category_columns
                )
            ]
        else:
            self._categorical_imputer = None

        self._metadata = {
            "original_rows": len(X),
            "final_rows": len(X),
            "removed_duplicates": 0,
            "removed_constant_columns": self._constant_columns.copy(),
            "numeric_columns": self._numeric_columns.copy(),
            "categorical_columns": categorical_columns,
            "encoded_columns": categorical_columns.copy(),
            "feature_count": self._output_feature_count(),
            "preprocessing_fit_scope": PREPROCESSING_FIT_SCOPE,
        }
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform features using parameters learned by fit."""
        if not self._metadata:
            raise ValueError("DataPreprocessor must be fitted before transform.")
        self._validate_dataframe(X)
        if X.columns.tolist() != self._feature_columns:
            raise ValueError("Feature columns do not match the fitted training data.")

        features = X.drop(columns=self._constant_columns)
        transformed: dict[str, pd.Series] = {}

        if self._numeric_columns:
            if self._numeric_imputer is None or self._scaler is None:
                raise RuntimeError("Numeric preprocessing was not initialized.")
            numeric_values = self._numeric_imputer.transform(
                features[self._numeric_columns]
            )
            scaled_values = self._scaler.transform(numeric_values)
            for index, column in enumerate(self._numeric_columns):
                transformed[column] = pd.Series(
                    scaled_values[:, index],
                    index=X.index,
                    name=column,
                )

        for column in self._binary_columns:
            values = self._categorical_series(features[column])
            imputer = self._binary_imputers[column]
            filled = imputer.transform(values.to_frame()).ravel()
            mapping = self._category_maps[column]
            transformed[column] = pd.Series(
                [mapping.get(value, -1) for value in filled],
                index=X.index,
                name=column,
                dtype=float,
            )

        if self._multi_category_columns:
            if self._categorical_imputer is None or self._one_hot_encoder is None:
                raise RuntimeError("Categorical preprocessing was not initialized.")
            categorical_values = self._categorical_frame(
                features,
                self._multi_category_columns,
            )
            imputed_categorical = self._categorical_imputer.transform(
                categorical_values
            )
            encoded_values = self._one_hot_encoder.transform(imputed_categorical)
            for index, column in enumerate(self._encoded_names):
                transformed[column] = pd.Series(
                    encoded_values[:, index],
                    index=X.index,
                    name=column,
                )

        return pd.DataFrame(transformed, index=X.index)

    def dataset_summary(self) -> dict[str, Any]:
        """Return metadata from the most recent training-only fit."""
        if not self._metadata:
            raise ValueError("No dataset has been preprocessed")
        return self._metadata.copy()

    def _output_feature_count(self) -> int:
        """Count transformed features from the fitted training schema."""
        return (
            len(self._numeric_columns)
            + len(self._binary_columns)
            + len(self._encoded_names)
        )

    @staticmethod
    def _categorical_series(values: pd.Series) -> pd.Series:
        """Normalize categories consistently while preserving missing values."""
        return values.map(lambda value: np.nan if pd.isna(value) else str(value))

    @classmethod
    def _categorical_frame(
        cls,
        features: pd.DataFrame,
        columns: list[str],
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {column: cls._categorical_series(features[column]) for column in columns},
            index=features.index,
        )

    @staticmethod
    def _validate_dataframe(df: pd.DataFrame) -> None:
        """Validate feature input before fitting or transforming."""
        if not isinstance(df, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame")
        if df.empty:
            raise ValueError("The dataset cannot be empty")
        if not df.columns.is_unique:
            raise ValueError("Feature column names must be unique")


class PreprocessedModel(BaseEstimator):
    """Expose a fitted estimator with its training-fitted preprocessor for inference."""

    def __init__(self, preprocessor: DataPreprocessor, estimator: Any) -> None:
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.is_fitted_ = True

    def predict(self, X: pd.DataFrame) -> Any:
        """Transform raw feature data before passing it to the fitted estimator."""
        return self.estimator.predict(self.preprocessor.transform(X))

    def predict_proba(self, X: pd.DataFrame) -> Any:
        """Return class probabilities when supported by the fitted estimator."""
        if not hasattr(self.estimator, "predict_proba"):
            raise AttributeError("The fitted estimator does not support predict_proba.")
        return self.estimator.predict_proba(self.preprocessor.transform(X))
