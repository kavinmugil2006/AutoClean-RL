import pandas as pd

from src.transformations.balancing import ClassBalancer


def test_balancing_legacy_checks():

    df = pd.DataFrame({
        "age": [20, 22, 24, 26, 28, 30, 32, 34, 36, 38,
                21, 23, 25, 27, 29, 31, 33, 35, 37, 39],
        "income": [20000, 22000, 24000, 26000, 28000,
                   30000, 32000, 34000, 36000, 38000,
                   21000, 23000, 25000, 27000, 29000,
                   31000, 33000, 35000, 37000, 39000],
        "target": [0] * 16 + [1] * 4,
    })

    original = df.copy(deep=True)

    # 1. Basic SMOTE balancing
    balancer = ClassBalancer(
        target="target",
        random_state=42,
        k_neighbors=5,
    )

    balanced = balancer.fit_resample(df)

    counts = balanced["target"].value_counts()

    assert counts[0] == counts[1]
    assert len(balanced) == 32
    assert balancer.is_fitted

    # 2. Automatic neighbor adjustment for small classes
    small_df = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "target": [0, 0, 0, 0, 1, 1],
    })

    small_balanced = ClassBalancer(
        target="target",
        k_neighbors=5,
    ).fit_resample(small_df)

    assert small_balanced["target"].value_counts().nunique() == 1

    # 3. Original data must remain unchanged
    pd.testing.assert_frame_equal(df, original)

    # 4. Missing target must fail
    try:
        ClassBalancer(target="missing").fit_resample(df)
        raise AssertionError("Missing target was accepted.")
    except ValueError:
        pass

    # 5. Categorical features must fail safely
    categorical_df = df.copy()
    categorical_df["city"] = ["Chennai"] * len(categorical_df)

    try:
        ClassBalancer(target="target").fit_resample(categorical_df)
        raise AssertionError("Categorical features were accepted.")
    except ValueError:
        pass

    print("========== SMOTE TEST PASSED ==========")
    print("Original class distribution:")
    print(df["target"].value_counts().to_dict())

    print("\nBalanced class distribution:")
    print(counts.to_dict())

    print("\nSmall minority class handling: PASSED")
    print("Original data unchanged: PASSED")
    print("Invalid target validation: PASSED")
    print("Categorical feature validation: PASSED")
