from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.preprocessing import (
    PolynomialFeatures,
    PowerTransformer,
)


class FeatureEngineer:
    """Fit feature transformations on training data and reuse them."""

    def __init__(
        self,
        method: str = "yeo_johnson",
        degree: int = 2,
        include_bias: bool = False,
    ):
        if method not in {"log", "yeo_johnson", "polynomial"}:
            raise ValueError(
                "Method must be log, yeo_johnson, or polynomial."
            )

        if degree < 2:
            raise ValueError("Polynomial degree must be at least 2.")

        self.method = method
        self.degree = degree
        self.include_bias = include_bias

        self.columns = []
        self.transformer = None
        self.is_fitted = False

    def fit(self, df: pd.DataFrame):
        if not isinstance(df, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if df.empty:
            raise ValueError("Cannot fit on an empty DataFrame.")

        self.columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if not self.columns:
            raise ValueError("No numerical columns available.")

        values = df[self.columns].replace(
            [np.inf, -np.inf], np.nan
        )

        if values.isna().any().any():
            raise ValueError(
                "Impute missing values before feature engineering."
            )

        if self.method == "log":
            if (values <= -1).any().any():
                raise ValueError(
                    "Log1p transformation requires values greater than -1."
                )

        elif self.method == "yeo_johnson":
            self.transformer = PowerTransformer(
                method="yeo-johnson",
                standardize=True,
            )
            self.transformer.fit(values)

        elif self.method == "polynomial":
            self.transformer = PolynomialFeatures(
                degree=self.degree,
                include_bias=self.include_bias,
            )
            self.transformer.fit(values)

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

        values = df[self.columns].replace(
            [np.inf, -np.inf], np.nan
        )

        if values.isna().any().any():
            raise ValueError(
                "Input contains missing or infinite numerical values."
            )

        if self.method == "log":
            if (values <= -1).any().any():
                raise ValueError(
                    "Log1p transformation requires values greater than -1."
                )
            transformed = np.log1p(values)

        elif self.method == "yeo_johnson":
            transformed = self.transformer.transform(values)

        else:
            transformed = self.transformer.transform(values)
            names = self.transformer.get_feature_names_out(self.columns)

            result = df.copy(deep=True)
            generated = pd.DataFrame(
                transformed,
                columns=names,
                index=df.index,
            )

            # Keep original columns only once.
            generated = generated.drop(
                columns=self.columns,
                errors="ignore",
            )

            return pd.concat([result, generated], axis=1)

        result = df.copy(deep=True)

        if isinstance(transformed, pd.DataFrame):
            transformed_values = transformed.to_numpy(dtype=float)
        else:
            transformed_values = np.asarray(transformed, dtype=float)

        for index, column in enumerate(self.columns):
            result[column] = transformed_values[:, index]

        return result

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)
