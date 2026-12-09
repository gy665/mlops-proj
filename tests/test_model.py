import json
import yaml

with open("reports/metrics.json", encoding="utf-8") as f:
    m = json.load(f)
with open("params.yaml", encoding="utf-8") as f:
    p = yaml.safe_load(f)["promotion"]


def test_non_regression():
    assert m["test"]["rmse"] <= p["rmse_max"]


def test_pas_de_memorisation():
    ecart = abs(m["test"]["rmse"] - m["train"]["rmse"])
    assert ecart <= p["ecart_train_test_max"]
