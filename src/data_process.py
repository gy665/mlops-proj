"""Step 1: raw data -> processed dataset.

Reads : data/raw/data.csv, params process.corr_threshold
Writes: data/processed/dataset.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGET = "SalePrice"


def load_params() -> dict:
    with open(ROOT / "params.yaml") as f:
        return yaml.safe_load(f)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep numeric columns only, drop the Id column and incomplete rows."""
    df = df.select_dtypes(include=[np.number])
    df = df.drop(columns=["Id"], errors="ignore")
    return df.dropna()


def select_features(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Keep the target plus variables whose |corr| with the target exceeds threshold."""
    corr = df.corr()[TARGET].drop(TARGET).abs()
    kept = corr[corr > threshold].index.tolist()
    return df[kept + [TARGET]]


def main() -> None:
    params = load_params()
    threshold = params["process"]["corr_threshold"]

    df = pd.read_csv(ROOT / "data" / "raw" / "data.csv")
    df = clean(df)
    df = select_features(df, threshold)

    out_dir = ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "dataset.csv", index=False)
    print(f"[data_process] threshold={threshold} -> {df.shape[1] - 1} features, {df.shape[0]} rows")


if __name__ == "__main__":
    main()
