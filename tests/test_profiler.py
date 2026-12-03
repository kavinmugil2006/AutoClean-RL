import numpy as np
import pandas as pd

from src.data.profiler import profile_dataset


def test_profiler_legacy_checks():

    # Create a reproducible sample classification dataset
    rng = np.random.default_rng(42)
    rows = 100

    df = pd.DataFrame({
        "age": rng.normal(30, 10, rows),
        "income": rng.normal(50000, 15000, rows),
        "city": rng.choice(["Chennai", "Mumbai", "Delhi"], rows),
        "purchases": rng.poisson(5, rows),
        "target": [0] * 80 + [1] * 20,
    })

    # Introduce missing values and an outlier
    df.loc[0:9, "age"] = np.nan
    df.loc[10, "income"] = 500000
    df.loc[20:24, "city"] = np.nan

    # Introduce one duplicate row
    df.loc[99] = df.loc[98]

    original_df = df.copy(deep=True)

    # Run profiler
    result = profile_dataset(df, target="target")

    # Verify output
    assert result["state"].shape == (13,)
    assert len(result["state_features"]) == 13
    assert np.isfinite(result["state"]).all()
    assert result["summary"]["rows"] == 100
    assert result["summary"]["feature_count"] == 4
    assert result["summary"]["numeric_features"] == 3
    assert result["summary"]["categorical_features"] == 1
    assert result["summary"]["duplicate_rows"] >= 1

    # Verify original data was not modified
    pd.testing.assert_frame_equal(df, original_df)

    print("\n========== PROFILER TEST PASSED ==========")
    print("\nDataset summary:")
    for key, value in result["summary"].items():
        print(f"{key}: {value}")

    print("\n13 RL state features:")
    for name, value in zip(
        result["state_features"], result["state"]
    ):
        print(f"{name}: {value:.4f}")

    print("\nMutual information:")
    print(result["mutual_information"])

    print("\nOriginal dataset unchanged: YES")
    print("All state values finite: YES")
