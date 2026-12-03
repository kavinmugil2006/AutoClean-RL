from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.preprocessing import LabelEncoder


STATE_FEATURES = [
    "missing_ratio_mean",
    "missing_ratio_max",
    "absolute_skewness_mean",
    "outlier_ratio_mean",
    "class_imbalance_ratio",
    "mean_absolute_correlation",
    "mean_adjusted_mutual_information",
    "log_rows",
    "log_features",
    "numeric_feature_ratio",
    "categorical_feature_ratio",
    "duplicate_row_ratio",
    "constant_feature_ratio",
]


def _safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _calculate_outlier_ratio(series: pd.Series) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna()

    if len(values) < 4:
        return 0.0

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    if not np.isfinite(iqr) or iqr == 0:
        return 0.0

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    return float(((values < lower) | (values > upper)).mean())


def _encode_features(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Encode features and identify discrete columns for MI estimation."""
    encoded = pd.DataFrame(index=df.index)
    discrete_mask = []

    for column in df.columns:
        series = df[column]

        is_boolean = pd.api.types.is_bool_dtype(series.dtype)
        is_categorical = (
            isinstance(series.dtype, pd.CategoricalDtype)
            or pd.api.types.is_object_dtype(series.dtype)
            or isinstance(series.dtype, pd.StringDtype)
        )

        if is_boolean or is_categorical:
            codes, _ = pd.factorize(series, use_na_sentinel=False)
            encoded[column] = codes
            discrete_mask.append(True)

        elif pd.api.types.is_numeric_dtype(series.dtype):
            values = pd.to_numeric(series, errors="coerce")
            values = values.replace([np.inf, -np.inf], np.nan)

            unique_values = values.dropna().unique()
            is_binary = (
                len(unique_values) <= 2
                and set(unique_values).issubset({0, 1})
            )

            median = values.median()
            encoded[column] = values.fillna(
                median if pd.notna(median) else 0
            )
            discrete_mask.append(is_binary)

        else:
            values = series.astype("string")
            codes, _ = pd.factorize(values, use_na_sentinel=False)
            encoded[column] = codes
            discrete_mask.append(True)

    encoded = encoded.replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    return encoded, np.asarray(discrete_mask, dtype=bool)



def _discretize_for_ami(
    series: pd.Series,
    *,
    continuous: bool,
    n_bins: int = 10,
) -> np.ndarray:
    """Discretize continuous values while preserving categorical values."""
    if continuous and pd.api.types.is_numeric_dtype(series.dtype):
        values = pd.to_numeric(series, errors="coerce")
        values = values.replace([np.inf, -np.inf], np.nan)

        unique_count = values.nunique(dropna=True)

        # Preserve binary and low-cardinality numeric features.
        # Factorization also gives missing values their own category.
        if unique_count <= n_bins:
            codes, _ = pd.factorize(values, use_na_sentinel=False)
            return codes.astype(int)

        valid = values.notna()
        result = np.full(len(series), -1, dtype=int)

        binned = pd.qcut(
            values[valid],
            q=n_bins,
            labels=False,
            duplicates="drop",
        )
        result[valid.to_numpy()] = np.asarray(binned, dtype=int)

        # Assign missing values a category beyond the quantile bins.
        missing_code = int(result[valid.to_numpy()].max()) + 1
        result[~valid.to_numpy()] = missing_code

        return result

    codes, _ = pd.factorize(series, use_na_sentinel=False)
    return codes.astype(int)



def _calculate_adjusted_mutual_information(
    df: pd.DataFrame,
    target: str | None,
    task_type: str = "classification",
) -> dict:
    """Calculate quantile-based adjusted MI for each feature and target."""
    if task_type not in {"classification", "regression"}:
        raise ValueError(
            "task_type must be 'classification' or 'regression'."
        )

    if target is None or target not in df.columns or len(df) < 2:
        return {}

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(
        df[target]
    ):
        raise ValueError("Regression targets must be numeric.")

    target_values = df[target]
    valid_target = target_values.notna()

    if valid_target.sum() < 2:
        return {}

    target_labels = _discretize_for_ami(
        target_values.loc[valid_target],
        continuous=(task_type == "regression"),
    )

    if np.unique(target_labels).size < 2:
        return {}

    results = {}

    for column in df.columns:
        if column == target:
            continue

        feature_values = df.loc[valid_target, column]
        feature_labels = _discretize_for_ami(
            feature_values,
            continuous=True,
        )

        if np.unique(feature_labels).size < 2:
            results[str(column)] = 0.0
            continue

        score = adjusted_mutual_info_score(
            target_labels,
            feature_labels,
            average_method="arithmetic",
        )
        results[str(column)] = float(score)

    return results


def _calculate_mutual_information(
    df: pd.DataFrame,
    target: str | None,
    task_type: str = "classification",
    random_state: int = 42,
) -> dict:
    if task_type not in {"classification", "regression"}:
        raise ValueError(
            "task_type must be 'classification' or 'regression'."
        )

    if target is None or target not in df.columns or len(df) < 5:
        return {}

    if task_type == "regression" and not pd.api.types.is_numeric_dtype(
        df[target]
    ):
        raise ValueError("Regression targets must be numeric.")

    features = df.drop(columns=[target])

    if features.empty:
        return {}

    try:
        X, discrete_mask = _encode_features(features)
        y = df[target]

        if y.isna().any():
            valid = y.notna()
            X = X.loc[valid]
            y = y.loc[valid]

        if len(y) < 5 or y.nunique() < 2:
            return {}

        if task_type == "regression":
            y_encoded = pd.to_numeric(y).to_numpy(dtype=float)
            scores = mutual_info_regression(
                X,
                y_encoded,
                discrete_features=discrete_mask,
                random_state=random_state,
            )
        else:
            y_encoded = LabelEncoder().fit_transform(y.astype(str))
            scores = mutual_info_classif(
                X,
                y_encoded,
                discrete_features=discrete_mask,
                random_state=random_state,
            )

        return {
            str(column): float(score)
            for column, score in zip(X.columns, scores)
        }

    except (ValueError, TypeError, FloatingPointError):
        return {}


def profile_dataset(
    df: pd.DataFrame,
    target: str | None = None,
    task_type: str = "classification",
    random_state: int = 42,
) -> dict:
    """
    Profile a tabular dataset without modifying the original DataFrame.

    Returns:
        summary: Dataset-level statistics.
        columns: Per-column quality information.
        mutual_information: Feature-to-target MI scores.
        state: Fixed-length NumPy vector for the RL environment.
        state_features: Names corresponding to state positions.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if task_type not in {"classification", "regression"}:
        raise ValueError(
            "task_type must be 'classification' or 'regression'."
        )

    if df.empty:
        raise ValueError("Dataset must contain at least one row and column.")

    if target is not None and target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")

    # Treat infinite numeric values as missing during profiling.
    # Work on a copy so the caller's original DataFrame is unchanged.
    df = df.replace([np.inf, -np.inf], np.nan)

    rows, total_columns = df.shape
    feature_df = df.drop(columns=[target]) if target else df

    if feature_df.empty:
        raise ValueError("Dataset must contain at least one feature column.")

    numeric_columns = feature_df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = [
        col for col in feature_df.columns if col not in numeric_columns
    ]

    missing_ratios = feature_df.isna().mean()
    skewness = feature_df[numeric_columns].skew().replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    outlier_ratios = {
        col: _calculate_outlier_ratio(feature_df[col])
        for col in numeric_columns
    }

    if len(numeric_columns) >= 2:
        correlations = (
            feature_df[numeric_columns]
            .corr()
            .abs()
            .to_numpy()
        )
        upper_indices = np.triu_indices_from(correlations, k=1)
        correlation_values = correlations[upper_indices]
        correlation_values = correlation_values[
            np.isfinite(correlation_values)
        ]
        mean_correlation = (
            float(correlation_values.mean())
            if len(correlation_values) else 0.0
        )
    else:
        mean_correlation = 0.0

    if target is not None and task_type == "classification":
        target_values = df[target].dropna()
        counts = target_values.value_counts(normalize=True)

        imbalance_ratio = (
            float(counts.min() / counts.max())
            if len(counts) > 1 else 1.0
        )
    else:
        imbalance_ratio = 1.0

    mutual_information = _calculate_mutual_information(
        df, target, task_type=task_type, random_state=random_state
    )
    adjusted_mutual_information = _calculate_adjusted_mutual_information(
        df, target, task_type=task_type
    )

    column_report = {}

    for column in df.columns:
        series = df[column]
        info = {
            "dtype": str(series.dtype),
            "missing_count": int(series.isna().sum()),
            "missing_ratio": float(series.isna().mean()),
            "unique_count": int(series.nunique(dropna=True)),
            "is_constant": bool(series.nunique(dropna=True) <= 1),
        }

        if column in numeric_columns:
            values = pd.to_numeric(series, errors="coerce")
            info.update({
                "mean": float(values.mean()) if values.notna().any() else None,
                "median": float(values.median()) if values.notna().any() else None,
                "std": float(values.std()) if values.notna().any() else None,
                "skewness": float(skewness.get(column, 0.0)),
                "outlier_ratio": outlier_ratios[column],
            })

        column_report[str(column)] = info

    feature_count = len(feature_df.columns)

    state_values = [
        float(missing_ratios.mean()),
        float(missing_ratios.max()),
        float(skewness.abs().mean()) if len(skewness) else 0.0,
        float(np.mean(list(outlier_ratios.values())))
        if outlier_ratios else 0.0,
        imbalance_ratio,
        mean_correlation,
        max(0.0, float(np.mean(list(adjusted_mutual_information.values()))))
        if adjusted_mutual_information else 0.0,
        float(np.log1p(rows)),
        float(np.log1p(feature_count)),
        _safe_ratio(len(numeric_columns), feature_count),
        _safe_ratio(len(categorical_columns), feature_count),
        float(df.duplicated().mean()),
        _safe_ratio(
            sum(feature_df[col].nunique(dropna=True) <= 1
                for col in feature_df.columns),
            feature_count,
        ),
    ]

    state = np.asarray(state_values, dtype=np.float32)
    state = np.nan_to_num(
        state, nan=0.0, posinf=0.0, neginf=0.0
    )

    return {
        "summary": {
            "rows": int(rows),
            "columns": int(total_columns),
            "feature_count": int(feature_count),
            "numeric_features": len(numeric_columns),
            "categorical_features": len(categorical_columns),
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_row_ratio": float(df.duplicated().mean()),
            "target": target,
        },
        "columns": column_report,
        "mutual_information": mutual_information,
        "adjusted_mutual_information": adjusted_mutual_information,
        "state": state,
        "state_features": STATE_FEATURES.copy(),
    }
