"""Matriz de entrada y entrenamiento del modelo XGBoost.

Qué entra al modelo:
- Variables de la transacción: monto, tipo de pago, países y monedas,
  transfronteriza, moneda distinta, hora y día de la semana.
- Variables por cuenta de src/features.py (solo historia pasada).

Qué NO entra, a propósito:
- Laundering_type: sale de la misma simulación que la etiqueta (fuga).
- Números de cuenta: el modelo memorizaría cuentas en vez de aprender patrones.
- Fecha o mes: el modelo debe servir para meses que no vio.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src.data import TARGET
from src.features import ALL_FEATURES

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "xgb.json"

CATEGORICAL = ["Payment_type", "Sender_bank_location", "Receiver_bank_location",
               "Payment_currency", "Received_currency"]
NUMERIC = ["Amount", "cross_border", "currency_mismatch", "hour", "weekday"] + ALL_FEATURES
FEATURE_NAMES = NUMERIC + CATEGORICAL

PARAMS = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "max_cat_to_onehot": 8,
    "nthread": -1,
    "seed": 42,
}


def make_X(df: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
    X = pd.concat([df[["Amount", "cross_border", "currency_mismatch", "hour", "weekday"]],
                   feats[ALL_FEATURES]], axis=1)
    for c in CATEGORICAL:
        X[c] = df[c]
    X["Amount"] = X["Amount"].astype("float32")
    return X[FEATURE_NAMES]


def train(X_tr, y_tr, X_va, y_va, num_boost_round: int = 2000,
          early_stopping_rounds: int = 100, params: dict | None = None) -> xgb.Booster:
    """Entrena con parada temprana según el PR-AUC de validación."""
    dtr = xgb.QuantileDMatrix(X_tr, y_tr, enable_categorical=True)
    dva = xgb.QuantileDMatrix(X_va, y_va, enable_categorical=True, ref=dtr)
    booster = xgb.train(params or PARAMS, dtr, num_boost_round=num_boost_round,
                        evals=[(dva, "validacion")],
                        early_stopping_rounds=early_stopping_rounds, verbose_eval=100)
    return booster


def predict(booster: xgb.Booster, X: pd.DataFrame) -> np.ndarray:
    d = xgb.DMatrix(X, enable_categorical=True)
    return booster.predict(d, iteration_range=(0, booster.best_iteration + 1))


def save(booster: xgb.Booster, path: Path = MODEL_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    booster.save_model(path)
