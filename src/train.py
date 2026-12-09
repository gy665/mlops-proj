"""Step 3: train a regression model (linear or random forest).

Reads : data/split/X_train.csv, y_train.csv, params.yaml
Writes: models/model.pkl
"""
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

ROOT = Path(__file__).resolve().parents[1]


def train_model(X_train: pd.DataFrame, y_train: pd.Series, train_params: dict):
    if train_params["model"] == "foret_aleatoire":
        model = RandomForestRegressor(random_state=train_params["seed"])
    else:
        model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def main() -> None:
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        train_params = yaml.safe_load(f)["train"]

    split_dir = ROOT / "data" / "split"
    X_train = pd.read_csv(split_dir / "X_train.csv")
    y_train = pd.read_csv(split_dir / "y_train.csv").squeeze("columns")

    model = train_model(X_train, y_train, train_params)

    model_dir = ROOT / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.pkl")
    print(f"[train] {train_params['model']} saved ({X_train.shape[1]} features)")


if __name__ == "__main__":
    main()