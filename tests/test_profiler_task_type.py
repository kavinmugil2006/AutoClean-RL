import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from src.data import profiler


def test_integer_regression_with_few_unique_values():
    df = pd.DataFrame({
        "feature": np.arange(20, dtype=float),
        "target": np.tile([1, 2, 3, 4, 5], 4),
    })

    def fake_mi(X, y, *, discrete_features, random_state):
        assert set(y) == {1, 2, 3, 4, 5}
        return np.zeros(X.shape[1])

    with patch(
        "src.data.profiler.mutual_info_regression",
        side_effect=fake_mi,
    ) as regression, patch(
        "src.data.profiler.mutual_info_classif",
    ) as classification:
        profiler._calculate_mutual_information(
            df, "target", task_type="regression"
        )

    regression.assert_called_once()
    classification.assert_not_called()


def test_multiclass_classification_with_more_than_ten_classes():
    df = pd.DataFrame({
        "feature": np.arange(30, dtype=float),
        "target": np.arange(30) % 15,
    })

    def fake_mi(X, y, *, discrete_features, random_state):
        assert len(np.unique(y)) == 15
        return np.zeros(X.shape[1])

    with patch(
        "src.data.profiler.mutual_info_classif",
        side_effect=fake_mi,
    ) as classification, patch(
        "src.data.profiler.mutual_info_regression",
    ) as regression:
        profiler._calculate_mutual_information(
            df, "target", task_type="classification"
        )

    classification.assert_called_once()
    regression.assert_not_called()


def test_default_task_type_is_classification():
    df = pd.DataFrame({
        "feature": np.arange(12, dtype=float),
        "target": [0, 1] * 6,
    })

    with patch(
        "src.data.profiler.mutual_info_classif",
        return_value=np.zeros(1),
    ) as classification:
        profiler._calculate_mutual_information(df, "target")

    classification.assert_called_once()


def test_invalid_task_type_raises_value_error():
    df = pd.DataFrame({
        "feature": np.arange(10),
        "target": [0, 1] * 5,
    })

    with pytest.raises(ValueError, match="task_type"):
        profiler.profile_dataset(
            df, target="target", task_type="clustering"
        )


def test_regression_uses_neutral_imbalance_ratio():
    df = pd.DataFrame({
        "feature": np.arange(20, dtype=float),
        "target": np.tile([1, 2, 3, 4, 5], 4),
    })

    with patch(
        "src.data.profiler.mutual_info_regression",
        return_value=np.zeros(1),
    ):
        result = profiler.profile_dataset(
            df, target="target", task_type="regression"
        )

    assert result["state"][4] == 1.0
    assert result["state"].shape == (13,)
    assert np.isfinite(result["state"]).all()


if __name__ == "__main__":
    tests = [
        test_integer_regression_with_few_unique_values,
        test_multiclass_classification_with_more_than_ten_classes,
        test_default_task_type_is_classification,
        test_invalid_task_type_raises_value_error,
        test_regression_uses_neutral_imbalance_ratio,
    ]

    for test in tests:
        test()
        print(f"PASSED: {test.__name__}")

    print("\\nALL TASK-TYPE TESTS PASSED")
