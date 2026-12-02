from __future__ import annotations

import math

import numpy as np
import pandas as pd


def introduce_corruption(
    df: pd.DataFrame,
    missing_rate: float = 0.05,
    outlier_rate: float = 0.02,
    duplicate_rate: float = 0.01,
    protected_columns: list[str] | None = None,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """
    Introduce controlled data-quality problems into a copy of a DataFrame.

    Rates:
        missing_rate: Fraction of eligible feature cells to make missing.
        outlier_rate: Fraction of eligible numeric cells to make extreme.
        duplicate_rate: Fraction of original rows to append as duplicates.

    Returns:
        corrupted_df: Corrupted copy of the input DataFrame.
        report: Counts of introduced corruption.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot corrupt an empty dataset.")

    rates = {
        "missing_rate": missing_rate,
        "outlier_rate": outlier_rate,
        "duplicate_rate": duplicate_rate,
    }

    for name, rate in rates.items():
        if not isinstance(rate, (int, float)) or not 0 <= rate <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")

    protected = set(protected_columns or [])
    unknown = protected.difference(df.columns)

    if unknown:
        raise ValueError(
            f"Protected columns not found: {sorted(unknown)}"
        )

    rng = np.random.default_rng(random_state)
    corrupted = df.copy(deep=True)

    feature_columns = [
        col for col in corrupted.columns if col not in protected
    ]

    report = {
        "missing_values_added": 0,
        "outliers_added": 0,
        "duplicate_rows_added": 0,
        "protected_columns": sorted(protected),
        "random_state": random_state,
    }

    # 1. Introduce missing values across eligible feature cells.
    eligible_cells = [
        (row, col)
        for row in range(len(corrupted))
        for col in feature_columns
    ]

    missing_count = math.ceil(len(eligible_cells) * missing_rate)

    if missing_count and eligible_cells:
        selected = rng.choice(
            len(eligible_cells),
            size=min(missing_count, len(eligible_cells)),
            replace=False,
        )

        for position in selected:
            row, col = eligible_cells[position]
            corrupted.iat[
                row, corrupted.columns.get_loc(col)
            ] = np.nan

        report["missing_values_added"] = len(selected)

    # 2. Introduce extreme values in numeric feature columns.
    numeric_columns = [
        col for col in feature_columns
        if pd.api.types.is_numeric_dtype(corrupted[col])
    ]

    eligible_numeric_cells = []

    for col in numeric_columns:
        values = pd.to_numeric(corrupted[col], errors="coerce")

        for row in range(len(corrupted)):
            if pd.notna(values.iloc[row]) and np.isfinite(values.iloc[row]):
                eligible_numeric_cells.append((row, col))

    outlier_count = math.ceil(
        len(eligible_numeric_cells) * outlier_rate
    )

    if outlier_count and eligible_numeric_cells:
        selected = rng.choice(
            len(eligible_numeric_cells),
            size=min(outlier_count, len(eligible_numeric_cells)),
            replace=False,
        )

        for position in selected:
            row, col = eligible_numeric_cells[position]

            values = pd.to_numeric(corrupted[col], errors="coerce")
            median = float(values.median())
            q1 = float(values.quantile(0.25))
            q3 = float(values.quantile(0.75))
            std = float(values.std()) if len(values) > 1 else 0.0

            scale = max(
                q3 - q1,
                std if np.isfinite(std) else 0.0,
                abs(median) * 0.1,
                1.0,
            )

            direction = rng.choice([-1, 1])
            extreme_value = median + direction * 10 * scale

            corrupted.iat[
                row, corrupted.columns.get_loc(col)
            ] = extreme_value

        report["outliers_added"] = len(selected)

    # 3. Append randomly selected rows as duplicates.
    duplicate_count = math.ceil(len(df) * duplicate_rate)

    if duplicate_count:
        selected_rows = rng.choice(
            len(df),
            size=duplicate_count,
            replace=True,
        )

        duplicates = df.iloc[selected_rows].copy()
        corrupted = pd.concat(
            [corrupted, duplicates],
            ignore_index=True,
        )

        report["duplicate_rows_added"] = duplicate_count

    return corrupted, report
