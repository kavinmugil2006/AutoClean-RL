import pandas as pd

from src.data.corruption import introduce_corruption


def test_corruption_legacy_checks():

    df = pd.DataFrame({
        "age": list(range(20, 120)),
        "income": [30000 + i * 1000 for i in range(100)],
        "city": ["Chennai", "Delhi", "Mumbai", "Bangalore"] * 25,
        "target": [0] * 80 + [1] * 20,
    })

    original = df.copy(deep=True)

    corrupted, report = introduce_corruption(
        df,
        missing_rate=0.05,
        outlier_rate=0.02,
        duplicate_rate=0.01,
        protected_columns=["target"],
        random_state=42,
    )

    # Basic shape and corruption checks
    assert len(corrupted) == 101
    assert report["missing_values_added"] > 0
    assert report["outliers_added"] > 0
    assert report["duplicate_rows_added"] == 1

    # Target must remain unchanged for original rows
    pd.testing.assert_series_equal(
        corrupted.loc[:99, "target"].reset_index(drop=True),
        original["target"].reset_index(drop=True),
    )

    # Original DataFrame must remain untouched
    pd.testing.assert_frame_equal(df, original)

    # Reproducibility
    corrupted_again, report_again = introduce_corruption(
        df,
        missing_rate=0.05,
        outlier_rate=0.02,
        duplicate_rate=0.01,
        protected_columns=["target"],
        random_state=42,
    )

    pd.testing.assert_frame_equal(corrupted, corrupted_again)
    assert report == report_again

    print("========== CORRUPTION TEST PASSED ==========")
    print("Original rows:", len(df))
    print("Corrupted rows:", len(corrupted))
    print("Missing values added:", report["missing_values_added"])
    print("Outliers added:", report["outliers_added"])
    print("Duplicate rows added:", report["duplicate_rows_added"])
    print("Target protection: PASSED")
    print("Original data unchanged: PASSED")
    print("Reproducibility: PASSED")
