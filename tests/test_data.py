import pandas as pd

X = pd.read_csv("data/split/X_test.csv")


def test_colonnes_attendues():
    assert "GrLivArea" in X.columns


def test_aucune_valeur_manquante():
    assert X.isna().sum().sum() == 0
