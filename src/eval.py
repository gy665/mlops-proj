"""Step 4: evaluate the model on train AND test.

Reads : models/model.pkl, data/split/*
Writes: reports/metrics.json
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    split_dir = ROOT / "data" / "split"
    model = joblib.load(ROOT / "models" / "model.pkl")

    metrics = {}
    for name in ("train", "test"):
        X = pd.read_csv(split_dir / f"X_{name}.csv")
        y = pd.read_csv(split_dir / f"y_{name}.csv").squeeze("columns")
        metrics[name] = compute_metrics(y, model.predict(X))

    report_dir = ROOT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    for name, m in metrics.items():
        print(f"[eval] {name:5s} RMSE={m['rmse']:,.0f}  MAE={m['mae']:,.0f}  R2={m['r2']:.4f}")


if __name__ == "__main__":
    main()
