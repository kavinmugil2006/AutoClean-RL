from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"


def load_csv(
    filename: str,
    target: str | None = None,
    data_dir: str | Path | None = None,
):
    """Load a CSV dataset and optionally separate its target."""
    base_dir = Path(data_dir).resolve() if data_dir else RAW_DATA_DIR.resolve()
    file_path = (base_dir / filename).resolve()

    if file_path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are currently supported.")

    if not file_path.is_relative_to(base_dir):
        raise ValueError("Dataset path must remain inside the data directory.")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_csv(file_path)

    if df.empty:
        raise ValueError("The dataset is empty.")

    if not df.columns.is_unique:
        raise ValueError("Dataset contains duplicate column names.")

    if target is None:
        return df

    if target not in df.columns:
        raise ValueError(f"Target column '{target}' was not found.")

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    if X.empty:
        raise ValueError("Dataset has no feature columns.")

    if y.isna().all():
        raise ValueError("Target column contains only missing values.")

    return X, y, df


def list_csv_datasets(
    data_dir: str | Path | None = None,
) -> list[str]:
    """List available CSV datasets."""
    base_dir = Path(data_dir) if data_dir else RAW_DATA_DIR

    if not base_dir.exists():
        return []

    return sorted(
        path.name for path in base_dir.glob("*.csv") if path.is_file()
    )
