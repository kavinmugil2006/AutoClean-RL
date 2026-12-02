from __future__ import annotations

import numpy as np
import pandas as pd


class OutlierHandler:
    """Fit outlier thresholds on training data and reuse them."""

    def __init__(
        self,
        method: str = "iqr",
        factor: float = 1.5,
        z_threshold: float = 3.0,
    ):
        if method not in {"iqr", "zscore"}:
            raise ValueError("Method must be 'iqr' or 'zscore'.")

        if factor <= 0 or z_threshold <= 0:
            raise ValueError("Threshold parameters must be positive.")

        self.method = method
        self.factor = factor
        self.z_threshold = z_threshold
        self.bounds = {}
        self.columns = []
        self.is_fitted = False

    def fit(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot fit on an empty DataFrame.")

        self.columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        self.bounds = {}

        for column in self.columns:
            values = pd.to_numeric(
                df[column], errors="coerce"
            ).replace([np.inf, -np.inf], np.nan).dropna()

            if values.empty:
                continue

            if self.method == "iqr":
                q1 = values.quantile(0.25)
                q3 = values.quantile(0.75)
                iqr = q3 - q1

                lower = q1 - self.factor * iqr
                upper = q3 + self.factor * iqr

            else:
                mean = values.mean()
                std = values.std(ddof=0)

                lower = mean - self.z_threshold * std
                upper = mean + self.z_threshold * std

            self.bounds[column] = (
                float(lower),
                float(upper),
            )

        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Call fit() before transform().")

        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing = set(self.columns) - set(df.columns)
        if missing:
            raise ValueError(
                f"Missing fitted numeric columns: {sorted(missing)}"
            )

        result = df.copy(deep=True)

        for column, (lower, upper) in self.bounds.items():
            values = pd.to_numeric(
                result[column], errors="coerce"
            )
            result[column] = values.clip(
                lower=lower,
                upper=upper,
            )

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
