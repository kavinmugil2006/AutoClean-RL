import pandas as pd

from src.transformations.imputation import DataFrameImputer


def test_imputation_legacy_checks():

    train = pd.DataFrame({
        "age": [20.0, 30.0, None, 40.0, 50.0],
        "income": [100.0, 200.0, 300.0, None, 500.0],
        "city": ["Chennai", "Delhi", None, "Chennai", "Delhi"],
        "target": [0, 1, 0, 1, 1],
    })

    validation = pd.DataFrame({
        "age": [None, 1000.0],
        "income": [None, 999999.0],
        "city": [None, "Mumbai"],
        "target": [0, 1],
    })

    train_original = train.copy(deep=True)
    validation_original = validation.copy(deep=True)

    # 1. Median imputation
    median_imputer = DataFrameImputer(
        strategy="median",
        target="target",
    )

    median_imputer.fit(train)

    # Training medians must be learned only from training data.
    assert median_imputer.numeric_imputer.statistics_[0] == 35.0
    assert median_imputer.numeric_imputer.statistics_[1] == 250.0

    train_clean = median_imputer.transform(train)
    validation_clean = median_imputer.transform(validation)

    assert train_clean["age"].isna().sum() == 0
    assert train_clean["income"].isna().sum() == 0
    assert train_clean["city"].isna().sum() == 0

    assert validation_clean["age"].iloc[0] == 35.0
    assert validation_clean["income"].iloc[0] == 250.0
    assert validation_clean["city"].iloc[0] == "Chennai"

    # Target must remain unchanged.
    pd.testing.assert_series_equal(
        train_clean["target"], train["target"]
    )

    # 2. KNN imputation
    knn_imputer = DataFrameImputer(
        strategy="knn",
        n_neighbors=2,
        target="target",
    )

    knn_imputer.fit(train)
    knn_clean = knn_imputer.transform(train)

    assert knn_clean[["age", "income"]].isna().sum().sum() == 0
    assert knn_clean["city"].isna().sum() == 0

    # 3. Original datasets must remain unchanged.
    pd.testing.assert_frame_equal(train, train_original)
    pd.testing.assert_frame_equal(validation, validation_original)

    # 4. Transform before fit must fail.
    unfitted = DataFrameImputer(strategy="median", target="target")

    try:
        unfitted.transform(train)
        raise AssertionError("Unfitted imputer was accepted.")
    except RuntimeError:
        pass

    print("========== IMPUTATION TEST PASSED ==========")
    print("Median imputation: PASSED")
    print("KNN imputation: PASSED")
    print("Categorical imputation: PASSED")
    print("Target protection: PASSED")
    print("Training-only statistics: PASSED")
    print("Original datasets unchanged: PASSED")
    print("Fit-before-transform validation: PASSED")
