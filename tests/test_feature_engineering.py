import numpy as np
import pandas as pd

from src.transformations.feature_engineering import FeatureEngineer


def test_feature_engineering_legacy_checks():

    df = pd.DataFrame({
        "income": [100, 200, 300, 500, 1000, 2000],
        "age": [20, 22, 25, 30, 35, 40],
        "balance": [-100, -50, 0, 50, 100, 200],
        "city": ["A", "B", "A", "B", "A", "B"],
    })

    original = df.copy(deep=True)

    # 1. Log transformation
    log_engineer = FeatureEngineer(method="log")
    log_clean = log_engineer.fit_transform(df[["income", "age", "city"]])

    assert np.isfinite(log_clean[["income", "age"]]).all().all()
    assert log_clean["income"].iloc[0] == np.log1p(100)

    # 2. Yeo-Johnson transformation
    yeo_engineer = FeatureEngineer(method="yeo_johnson")
    yeo_clean = yeo_engineer.fit_transform(df)

    assert np.isfinite(yeo_clean[["income", "age", "balance"]]).all().all()
    assert yeo_clean["balance"].min() < 0

    # 3. Polynomial feature generation
    poly_engineer = FeatureEngineer(
        method="polynomial",
        degree=2,
    )
    poly_clean = poly_engineer.fit_transform(df)

    assert poly_clean.shape[1] > df.shape[1]
    assert "income age" in poly_clean.columns
    assert "income^2" in poly_clean.columns
    assert poly_clean.columns.is_unique

    # 4. Categorical column preservation
    pd.testing.assert_series_equal(log_clean["city"], df["city"])
    pd.testing.assert_series_equal(yeo_clean["city"], df["city"])

    # 5. Original data must remain unchanged
    pd.testing.assert_frame_equal(df, original)

    # 6. Transform before fit must fail
    unfitted = FeatureEngineer(method="log")

    try:
        unfitted.transform(df)
        raise AssertionError("Unfitted engineer was accepted.")
    except RuntimeError:
        pass

    print("========== FEATURE ENGINEERING TEST PASSED ==========")
    print("Log transformation: PASSED")
    print("Yeo-Johnson transformation: PASSED")
    print("Polynomial features: PASSED")
    print("Negative value support: PASSED")
    print("Categorical preservation: PASSED")
    print("Original data unchanged: PASSED")
    print("Fit-before-transform validation: PASSED")
    print("\nOriginal columns:", df.shape[1])
    print("Polynomial columns:", poly_clean.shape[1])
    print("\nGenerated polynomial columns:")
    print(list(poly_clean.columns))
