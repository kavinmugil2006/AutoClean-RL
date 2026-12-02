from __future__ import annotations

import pandas as pd

from imblearn.over_sampling import SMOTE


class ClassBalancer:
    """Balance training data using SMOTE."""

    def __init__(
        self,
        target: str,
        random_state: int = 42,
        k_neighbors: int = 5,
    ):
        if not target:
            raise ValueError("A target column is required.")

        if k_neighbors < 1:
            raise ValueError("k_neighbors must be at least 1.")

        self.target = target
        self.random_state = random_state
        self.k_neighbors = k_neighbors
        self.is_fitted = False
        self.sampling_strategy_ = None

    def fit_resample(self, df: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot balance an empty dataset.")

        if self.target not in df.columns:
            raise ValueError(f"Target '{self.target}' was not found.")

        X = df.drop(columns=[self.target])
        y = df[self.target]

        if X.empty:
            raise ValueError("No feature columns available.")

        if y.isna().any():
            raise ValueError("Target contains missing values.")

        if y.nunique() < 2:
            raise ValueError("SMOTE requires at least two target classes.")

        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in X.dtypes):
            raise ValueError(
                "SMOTE requires numerical features. Encode categorical "
                "features before applying it."
            )

        if X.isna().any().any():
            raise ValueError("Impute missing feature values before SMOTE.")

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each minority class needs at least two samples for SMOTE."
            )

        neighbors = min(
            self.k_neighbors,
            int(class_counts.min()) - 1,
        )

        sampler = SMOTE(
            random_state=self.random_state,
            k_neighbors=neighbors,
        )

        X_resampled, y_resampled = sampler.fit_resample(X, y)

        result = pd.DataFrame(
            X_resampled,
            columns=X.columns,
        )
        result[self.target] = y_resampled

        self.is_fitted = True
        self.sampling_strategy_ = sampler.sampling_strategy_

        return result

