import numpy as np
import pandas as pd
import pytest

from src.data.profiler import (
    _calculate_adjusted_mutual_information,
    _discretize_for_ami,
)


def test_classification_ami_is_bounded():
    df = pd.DataFrame({
        "signal": [0, 1] * 50,
        "target": [0, 1] * 50,
    })

    result = _calculate_adjusted_mutual_information(
        df, "target", task_type="classification"
    )

    assert "signal" in result
    assert 0.0 <= result["signal"] <= 1.0


def test_perfect_classification_association_has_ami_one():
    df = pd.DataFrame({
        "signal": [0, 1] * 50,
        "target": [0, 1] * 50,
    })

    result = _calculate_adjusted_mutual_information(
        df, "target", task_type="classification"
    )

    assert result["signal"] == pytest.approx(1.0)


def test_independent_classification_feature_has_no_positive_association():
    df = pd.DataFrame({
        "feature": np.tile(np.arange(10), 10),
        "target": np.repeat([0, 1], 50),
    })

    result = _calculate_adjusted_mutual_information(
        df, "target", task_type="classification"
    )

    assert -1.0 <= result["feature"] <= 0.05


def test_regression_ami_handles_continuous_target():
    target = np.tile(np.arange(10), 10)
    df = pd.DataFrame({
        "signal": target.copy(),
        "independent": np.repeat(np.arange(10), 10),
        "target": target,
    })

    result = _calculate_adjusted_mutual_information(
        df, "target", task_type="regression"
    )

    assert result["signal"] == pytest.approx(1.0)
    assert -1.0 <= result["independent"] <= 0.05



def test_constant_feature_has_zero_ami():
    df = pd.DataFrame({
        "constant": [5] * 20,
        "target": [0, 1] * 10,
    })

    result = _calculate_adjusted_mutual_information(
        df, "target", task_type="classification"
    )

    assert result["constant"] == pytest.approx(0.0)


def test_invalid_task_type_raises_value_error():
    df = pd.DataFrame({
        "feature": np.arange(20),
        "target": [0, 1] * 10,
    })

    with pytest.raises(ValueError, match="task_type"):
        _calculate_adjusted_mutual_information(
            df, "target", task_type="clustering"
        )


def test_profile_preserves_raw_mi_and_uses_mean_signed_ami(monkeypatch):
    from src.data import profiler

    df = pd.DataFrame({
        "feature_a": np.arange(20),
        "feature_b": np.arange(20)[::-1],
        "target": [0, 1] * 10,
    })

    raw_scores = {"feature_a": 0.75, "feature_b": 0.25}
    ami_scores = {"feature_a": 0.6, "feature_b": -0.2}

    monkeypatch.setattr(
        profiler,
        "_calculate_mutual_information",
        lambda df, target, task_type="classification", random_state=42: raw_scores.copy(),
    )
    monkeypatch.setattr(
        profiler,
        "_calculate_adjusted_mutual_information",
        lambda df, target, task_type="classification": ami_scores.copy(),
    )

    result = profiler.profile_dataset(df, target="target")

    assert result["mutual_information"] == raw_scores
    assert result["adjusted_mutual_information"] == ami_scores
    assert result["state"][6] == pytest.approx(0.2)
    assert result["state"].shape == (13,)
    assert np.isfinite(result["state"]).all()


def test_profile_forwards_regression_task_type_to_both_mi_calculators(
    monkeypatch,
):
    from src.data import profiler

    df = pd.DataFrame({
        "feature": np.arange(20, dtype=float),
        "target": np.linspace(0, 1, 20),
    })

    received_tasks = []

    def fake_raw_mi(df, target, task_type="classification", random_state=42):
        received_tasks.append(("raw", task_type))
        return {"feature": 0.4}

    def fake_adjusted_mi(df, target, task_type="classification"):
        received_tasks.append(("adjusted", task_type))
        return {"feature": 0.7}

    monkeypatch.setattr(
        profiler, "_calculate_mutual_information", fake_raw_mi
    )
    monkeypatch.setattr(
        profiler, "_calculate_adjusted_mutual_information",
        fake_adjusted_mi,
    )

    result = profiler.profile_dataset(
        df, target="target", task_type="regression"
    )

    assert received_tasks == [
        ("raw", "regression"),
        ("adjusted", "regression"),
    ]
    assert result["adjusted_mutual_information"] == {"feature": 0.7}
    assert result["state"][6] == pytest.approx(0.7)
    assert result["state"].shape == (13,)
    assert np.isfinite(result["state"]).all()


def test_negative_mean_ami_maps_to_zero_state_value(monkeypatch):
    from src.data import profiler

    df = pd.DataFrame({
        "feature_a": np.arange(20),
        "feature_b": np.arange(20)[::-1],
        "target": [0, 1] * 10,
    })

    monkeypatch.setattr(
        profiler,
        "_calculate_mutual_information",
        lambda df, target, task_type="classification", random_state=42: {},
    )
    monkeypatch.setattr(
        profiler,
        "_calculate_adjusted_mutual_information",
        lambda df, target, task_type="classification": {
            "feature_a": -0.1,
            "feature_b": -0.3,
        },
    )

    result = profiler.profile_dataset(df, target="target")

    assert result["state"][6] == pytest.approx(0.0)

def test_adjusted_mutual_information_preserves_negative_scores(monkeypatch):
    from src.data import profiler

    df = pd.DataFrame({
        "feature": np.arange(20, dtype=float),
        "target": [0, 1] * 10,
    })

    monkeypatch.setattr(
        profiler,
        "adjusted_mutual_info_score",
        lambda *args, **kwargs: -0.125,
    )

    result = _calculate_adjusted_mutual_information(
        df, "target", task_type="classification"
    )

    assert result["feature"] == pytest.approx(-0.125)

def test_all_missing_feature_has_zero_ami():
    df = pd.DataFrame({
        "all_missing": [np.nan] * 20,
        "target": [0, 1] * 10,
    })

    result = _calculate_adjusted_mutual_information(df, "target")

    assert result["all_missing"] == pytest.approx(0.0)


def test_partially_missing_numeric_feature_is_handled():
    target = np.array([0, 1] * 50)
    feature = target.astype(float)
    feature[::5] = np.nan

    df = pd.DataFrame({
        "feature": feature,
        "target": target,
    })

    result = _calculate_adjusted_mutual_information(df, "target")

    assert "feature" in result
    assert np.isfinite(result["feature"])


def test_partially_missing_categorical_feature_is_handled():
    df = pd.DataFrame({
        "feature": ["A", "B", None, "B"] * 25,
        "target": [0, 1, 0, 1] * 25,
    })

    result = _calculate_adjusted_mutual_information(df, "target")

    assert "feature" in result
    assert np.isfinite(result["feature"])


def test_missing_target_rows_are_excluded():
    df = pd.DataFrame({
        "feature": [0, 1] * 10,
        "target": [0, 1] * 10,
    })
    df.loc[[0, 1, 2, 3], "target"] = np.nan

    result = _calculate_adjusted_mutual_information(df, "target")

    assert "feature" in result
    assert np.isfinite(result["feature"])


def test_non_numeric_regression_target_raises_value_error():
    df = pd.DataFrame({
        "feature": np.arange(20),
        "target": ["low", "high"] * 10,
    })

    with pytest.raises(ValueError, match="numeric"):
        _calculate_adjusted_mutual_information(
            df, "target", task_type="regression"
        )

def test_binary_numeric_feature_preserves_categories():
    series = pd.Series([0, 1] * 50)

    labels = _discretize_for_ami(series, continuous=True)

    assert np.unique(labels).size == 2


def test_low_cardinality_numeric_feature_preserves_categories():
    series = pd.Series([0, 1, 2, 3] * 25)

    labels = _discretize_for_ami(series, continuous=True)

    assert np.unique(labels).size == 4


def test_binary_feature_ami_detects_strong_association():
    target = np.tile([0, 1], 100)

    df = pd.DataFrame({
        "binary_signal": target.copy(),
        "target": target,
    })

    result = _calculate_adjusted_mutual_information(
        df, "target"
    )

    assert result["binary_signal"] == pytest.approx(1.0)


def test_unbalanced_binary_numeric_feature_preserves_categories():
    series = pd.Series([0] * 60 + [1] * 40)

    labels = _discretize_for_ami(series, continuous=True)

    assert np.unique(labels).size == 2


def test_noisy_binary_signal_retains_positive_ami():
    target = np.array([0] * 50 + [1] * 50)
    signal = target.copy()

    # Flip 10 observations to create a strong but imperfect relationship.
    signal[:10] = 1 - signal[:10]

    df = pd.DataFrame({
        "binary_signal": signal,
        "target": target,
    })

    result = _calculate_adjusted_mutual_information(df, "target")

    assert result["binary_signal"] > 0.5
