"""Step 3: train a linear regression.

Reads : data/split/X_train.csv, y_train.csv
Writes: models/model.pkl
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]


def train_model(X_train: pd.DataFrame, y_train: pd.Series) -> LinearRegression:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def main() -> None:
    split_dir = ROOT / "data" / "split"
    X_train = pd.read_csv(split_dir / "X_train.csv")
    y_train = pd.read_csv(split_dir / "y_train.csv").squeeze("columns")

    model = train_model(X_train, y_train)

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.pkl")
    print(f"[train] model saved ({X_train.shape[1]} features)")


if __name__ == "__main__":
    main()
