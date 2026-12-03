import numpy as np
import pandas as pd
from unittest.mock import patch

from src.data import profiler
from src.data.profiler import _encode_features


def test_feature_encoding_returns_discrete_mask():
    df = pd.DataFrame({
        "city": ["Chennai", "Delhi", "Mumbai", "Chennai"],
        "segment": pd.Series(
            ["A", "B", "A", "B"], dtype="category"
        ),
        "active": [True, False, True, False],
        "binary_numeric": [0, 1, 0, 1],
        "age": [20.5, 30.2, 40.1, 50.8],
        "age_group": pd.Series(
            [1, 2, 1, 2], dtype="category"
        ),
    })

    X, discrete_mask = _encode_features(df)

    assert list(X.columns) == list(df.columns)
    assert X.shape == df.shape
    assert discrete_mask.dtype == bool

    expected = np.array(
        [True, True, True, True, False, True]
    )

    np.testing.assert_array_equal(discrete_mask, expected)
    assert np.isfinite(X.to_numpy(dtype=float)).all()


def test_missing_category_does_not_collide_with_real_value():
    df = pd.DataFrame({
        "category": pd.Series(
            ["A", None, "__MISSING__", "B"],
            dtype="string",
        )
    })

    X, discrete_mask = _encode_features(df)

    assert discrete_mask.tolist() == [True]
    assert X["category"].nunique() == 4


def test_classification_mi_receives_discrete_feature_mask():
    df = pd.DataFrame({
        "city": ["A", "B", "C"] * 4,
        "binary": [0, 1] * 6,
        "age": list(range(12)),
        "target": [0, 1] * 6,
    })

    def fake_mi(X, y, *, discrete_features, random_state):
        np.testing.assert_array_equal(
            discrete_features, [True, True, False]
        )
        assert random_state == 42
        return np.zeros(X.shape[1])

    with patch(
        "src.data.profiler.mutual_info_classif",
        side_effect=fake_mi,
    ):
        result = profiler._calculate_mutual_information(
            df, "target", task_type="classification"
        )

    assert list(result) == ["city", "binary", "age"]


def test_regression_mi_receives_discrete_feature_mask():
    df = pd.DataFrame({
        "city": ["A", "B", "C"] * 4,
        "binary": [0, 1] * 6,
        "age": list(range(12)),
        "target": np.arange(12, dtype=float),
    })

    def fake_mi(X, y, *, discrete_features, random_state):
        np.testing.assert_array_equal(
            discrete_features, [True, True, False]
        )
        assert random_state == 42
        return np.zeros(X.shape[1])

    with patch(
        "src.data.profiler.mutual_info_regression",
        side_effect=fake_mi,
    ):
        result = profiler._calculate_mutual_information(
            df, "target", task_type="regression"
        )

    assert list(result) == ["city", "binary", "age"]

def test_classification_mi_receives_custom_random_state():
    df = pd.DataFrame({
        "city": ["A", "B", "C"] * 4,
        "binary": [0, 1] * 6,
        "age": list(range(12)),
        "target": [0, 1] * 6,
    })

    def fake_mi(X, y, *, discrete_features, random_state):
        assert random_state == 123
        return np.zeros(X.shape[1])

    with patch(
        "src.data.profiler.mutual_info_classif",
        side_effect=fake_mi,
    ):
        profiler._calculate_mutual_information(
            df, "target", task_type="classification",
            random_state=123,
        )


def test_regression_mi_receives_custom_random_state():
    df = pd.DataFrame({
        "city": ["A", "B", "C"] * 4,
        "binary": [0, 1] * 6,
        "age": list(range(12)),
        "target": np.arange(12, dtype=float),
    })

    def fake_mi(X, y, *, discrete_features, random_state):
        assert random_state == 123
        return np.zeros(X.shape[1])

    with patch(
        "src.data.profiler.mutual_info_regression",
        side_effect=fake_mi,
    ):
        profiler._calculate_mutual_information(
            df, "target", task_type="regression",
            random_state=123,
        )

if __name__ == "__main__":
    tests = [
        test_feature_encoding_returns_discrete_mask,
        test_missing_category_does_not_collide_with_real_value,
        test_classification_mi_receives_discrete_feature_mask,
        test_regression_mi_receives_discrete_feature_mask,
        test_classification_mi_receives_custom_random_state,
        test_regression_mi_receives_custom_random_state,
    ]

    for test in tests:
        test()
        print(f"PASSED: {test.__name__}")

    print("\nALL MUTUAL INFORMATION ENCODING TESTS PASSED")
