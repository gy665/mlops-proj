"""Step 4: evaluate the model on train AND test.

Reads : models/model.pkl, data/split/*
Writes: reports/metrics.json
"""
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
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

    # --- Instrumentation MLflow (Atelier 7) ---
    with open(ROOT / "params.yaml", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()

    flat_metrics = {
        "rmse_train": metrics["train"]["rmse"],
        "mae_train": metrics["train"]["mae"],
        "r2_train": metrics["train"]["r2"],
        "rmse_test": metrics["test"]["rmse"],
        "mae_test": metrics["test"]["mae"],
        "r2_test": metrics["test"]["r2"],
        "ecart_rmse": abs(metrics["test"]["rmse"] - metrics["train"]["rmse"]),
    }

    with mlflow.start_run():
        mlflow.log_params({**params["process"], **params["split"], **params["train"]})
        mlflow.log_metrics(flat_metrics)
        mlflow.sklearn.log_model(
         model,
         name="model",
         registered_model_name="immoscore-price-estimator",
         skops_trusted_types=["sklearn.tree._tree.Tree"],
     )
        mlflow.set_tag("git_commit", sha)
        mlflow.log_artifact(str(ROOT / "dvc.lock"))


if __name__ == "__main__":
    main()