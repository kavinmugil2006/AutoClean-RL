from __future__ import annotations

import pandas as pd

from sklearn.impute import KNNImputer, SimpleImputer


class DataFrameImputer:
    """Fit imputers on training data and reuse them on other datasets."""

    def __init__(
        self,
        strategy: str = "median",
        n_neighbors: int = 5,
        target: str | None = None,
    ):
        if strategy not in {"median", "knn"}:
            raise ValueError("Strategy must be 'median' or 'knn'.")

        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1.")

        self.strategy = strategy
        self.n_neighbors = n_neighbors
        self.target = target

        self.numeric_columns = []
        self.categorical_columns = []
        self.numeric_imputer = None
        self.categorical_imputer = None
        self.feature_columns = None
        self.is_fitted = False

    def fit(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot fit an imputer on an empty dataset.")

        if self.target is not None and self.target not in df.columns:
            raise ValueError(f"Target column '{self.target}' was not found.")

        features = df.drop(columns=[self.target]) if self.target else df

        if features.empty:
            raise ValueError("No feature columns available for imputation.")

        self.feature_columns = list(features.columns)

        self.numeric_columns = features.select_dtypes(
            include="number"
        ).columns.tolist()

        self.categorical_columns = [
            col for col in features.columns
            if col not in self.numeric_columns
        ]

        if self.numeric_columns:
            if self.strategy == "median":
                self.numeric_imputer = SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                )
            else:
                self.numeric_imputer = KNNImputer(
                    n_neighbors=self.n_neighbors,
                    keep_empty_features=True,
                )

            self.numeric_imputer.fit(features[self.numeric_columns])

        if self.categorical_columns:
            self.categorical_imputer = SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True,
            )
            self.categorical_imputer.fit(
                features[self.categorical_columns]
            )

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before transform().")

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if self.target is not None and self.target not in df.columns:
            raise ValueError(f"Target column '{self.target}' was not found.")

        features = df.drop(columns=[self.target]) if self.target else df

        if list(features.columns) != self.feature_columns:
            raise ValueError(
                "Input feature columns or their order differ from fitted data."
            )

        result = df.copy(deep=True)

        if self.numeric_columns:
            result.loc[:, self.numeric_columns] = (
                self.numeric_imputer.transform(
                    features[self.numeric_columns]
                )
            )

        if self.categorical_columns:
            result.loc[:, self.categorical_columns] = (
                self.categorical_imputer.transform(
                    features[self.categorical_columns]
                )
            )

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
