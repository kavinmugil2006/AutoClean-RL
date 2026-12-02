import numpy as np
import pandas as pd

from src.data.profiler import profile_dataset


def test_without_target():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35, 40, 45],
        "city": ["Chennai", "Delhi", "Mumbai"] * 2,
    })

    result = profile_dataset(df)

    assert result["mutual_information"] == {}
    assert result["state"][4] == 1.0
    assert np.isfinite(result["state"]).all()


def test_all_missing_and_constant_columns():
    df = pd.DataFrame({
        "all_missing": [np.nan] * 10,
        "constant": [5] * 10,
        "varying": list(range(10)),
        "target": [0, 1] * 5,
    })

    result = profile_dataset(df, target="target")

    assert np.isfinite(result["state"]).all()
    assert result["columns"]["all_missing"]["missing_ratio"] == 1.0
    assert result["columns"]["constant"]["is_constant"] is True
    assert result["state"][12] > 0


def test_infinite_values():
    df = pd.DataFrame({
        "feature": [1.0, 2.0, np.inf, 4.0, -np.inf, 6.0],
        "target": [0, 1, 0, 1, 0, 1],
    })

    result = profile_dataset(df, target="target")

    assert np.isfinite(result["state"]).all()

    feature_report = result["columns"]["feature"]

    assert feature_report["missing_count"] == 2
    assert np.isclose(feature_report["missing_ratio"], 2 / 6)
    assert np.isclose(feature_report["mean"], 3.25)
    assert np.isclose(feature_report["median"], 3.0)
    assert np.isclose(result["state"][0], 2 / 6)


def test_small_dataset():
    df = pd.DataFrame({
        "feature": [1, 2, 3, 4],
        "target": [0, 1, 0, 1],
    })

    result = profile_dataset(df, target="target")

    assert result["mutual_information"] == {}
    assert np.isfinite(result["state"]).all()


def test_mutual_information_reproducibility():
    rng = np.random.default_rng(42)
    rows = 100

    signal = rng.normal(size=rows)
    df = pd.DataFrame({
        "signal": signal,
        "noise": rng.normal(size=rows),
        "category": rng.choice(["A", "B", "C"], rows),
        "target": (signal > 0).astype(int),
    })

    first = profile_dataset(df, target="target")
    second = profile_dataset(df, target="target")

    assert first["mutual_information"] == second["mutual_information"]


def test_original_dataframe_unchanged():
    df = pd.DataFrame({
        "feature": [1.0, np.nan, 3.0, 4.0, 5.0],
        "category": ["A", "B", "A", "C", "B"],
        "target": [0, 1, 0, 1, 0],
    })

    original = df.copy(deep=True)

    profile_dataset(df, target="target")

    pd.testing.assert_frame_equal(df, original)


if __name__ == "__main__":
    tests = [
        test_without_target,
        test_all_missing_and_constant_columns,
        test_infinite_values,
        test_small_dataset,
        test_mutual_information_reproducibility,
        test_original_dataframe_unchanged,
    ]

    for test in tests:
        test()
        print(f"PASSED: {test.__name__}")

    print("\nALL PROFILER EDGE-CASE TESTS PASSED")
