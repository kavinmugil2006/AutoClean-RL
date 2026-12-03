import pandas as pd
from pathlib import Path

from src.data.loader import load_csv, list_csv_datasets


def test_loader_reads_csv_and_validates_target(tmp_path):

    # Create temporary test directory
    test_dir = tmp_path
    test_dir.mkdir(parents=True, exist_ok=True)

    # Create sample dataset
    sample = pd.DataFrame({
        "age": [21, 25, 30, 35, 40],
        "income": [20000, 30000, 45000, 50000, 60000],
        "city": ["Chennai", "Delhi", "Mumbai", "Chennai", "Delhi"],
        "target": [0, 0, 1, 1, 1]
    })

    sample.to_csv(test_dir / "sample.csv", index=False)

    # Test full dataset loading
    loaded = load_csv("sample.csv", data_dir=test_dir)
    assert loaded.shape == (5, 4)

    # Test target separation
    X, y, original = load_csv(
        "sample.csv",
        target="target",
        data_dir=test_dir
    )

    assert X.shape == (5, 3)
    assert len(y) == 5
    assert "target" not in X.columns
    assert y.name == "target"

    # Test dataset listing
    datasets = list_csv_datasets(test_dir)
    assert "sample.csv" in datasets

    # Test invalid target
    try:
        load_csv("sample.csv", target="unknown", data_dir=test_dir)
        raise AssertionError("Invalid target was accepted.")
    except ValueError:
        pass

    print("========== LOADER TEST PASSED ==========")
    print("Dataset shape:", loaded.shape)
    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)
    print("Available datasets:", datasets)
    print("Invalid target validation: PASSED")
