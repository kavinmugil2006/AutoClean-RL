import pandas as pd

from src.transformations.outlier import OutlierHandler


def test_outlier_legacy_checks():

    train = pd.DataFrame({
        "age": [20, 22, 23, 24, 25, 26, 27, 28, 30, 32, 1000],
        "income": [100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200],
        "city": ["A", "B", "A", "B", "A", "B", "A", "B", "A", "B", "A"],
    })

    validation = pd.DataFrame({
        "age": [2000],
        "income": [999999],
        "city": ["C"],
    })

    train_original = train.copy(deep=True)
    validation_original = validation.copy(deep=True)

    # 1. IQR clipping
    iqr_handler = OutlierHandler(method="iqr", factor=1.5)
    iqr_handler.fit(train)

    iqr_clean = iqr_handler.transform(train)
    validation_clean = iqr_handler.transform(validation)

    assert iqr_clean["age"].max() < 1000
    assert validation_clean["age"].iloc[0] == iqr_handler.bounds["age"][1]
    assert validation_clean["income"].iloc[0] == iqr_handler.bounds["income"][1]

    # 2. Z-score clipping
    z_handler = OutlierHandler(method="zscore", z_threshold=2.0)
    z_handler.fit(train)

    z_clean = z_handler.transform(train)

    for column, (lower, upper) in z_handler.bounds.items():
        assert z_clean[column].min() >= lower
        assert z_clean[column].max() <= upper

    # 3. Non-numeric columns must remain unchanged.
    pd.testing.assert_series_equal(
        iqr_clean["city"], train["city"]
    )

    # 4. Original data must remain unchanged.
    pd.testing.assert_frame_equal(train, train_original)
    pd.testing.assert_frame_equal(validation, validation_original)

    # 5. Transform before fit must fail.
    unfitted = OutlierHandler()

    try:
        unfitted.transform(train)
        raise AssertionError("Unfitted handler was accepted.")
    except RuntimeError:
        pass

    print("========== OUTLIER TEST PASSED ==========")
    print("IQR clipping: PASSED")
    print("Z-score clipping: PASSED")
    print("Validation threshold isolation: PASSED")
    print("Categorical preservation: PASSED")
    print("Original data unchanged: PASSED")
    print("Fit-before-transform validation: PASSED")
    print("\nLearned IQR bounds:")
    for column, bounds in iqr_handler.bounds.items():
        print(f"{column}: {bounds}")
