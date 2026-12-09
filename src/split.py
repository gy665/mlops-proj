"""Step 2: processed dataset -> train/test split (stratified on binned target).

Reads : data/processed/dataset.csv, params split.test_size / n_bins / seed
Writes: data/split/X_train.csv, y_train.csv, X_test.csv, y_test.csv
"""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
TARGET = "SalePrice"


def load_params() -> dict:
    with open(ROOT / "params.yaml") as f:
        return yaml.safe_load(f)


def split_data(df: pd.DataFrame, test_size: float, n_bins: int, seed: int):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    bins = pd.qcut(y, q=n_bins, labels=False, duplicates="drop")
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=bins)


def main() -> None:
    p = load_params()["split"]

    df = pd.read_csv(ROOT / "data" / "processed" / "dataset.csv")
    X_train, X_test, y_train, y_test = split_data(df, p["test_size"], p["n_bins"], p["seed"])

    out_dir = ROOT / "data" / "split"
    out_dir.mkdir(parents=True, exist_ok=True)
    X_train.to_csv(out_dir / "X_train.csv", index=False)
    X_test.to_csv(out_dir / "X_test.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)
    print(f"[split] seed={p['seed']} -> train={len(X_train)}, test={len(X_test)}")


if __name__ == "__main__":
    main()
