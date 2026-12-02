"""Carga y validación del dataset SAML-D.

El CSV original (~9,5 millones de filas) se lee una vez, se valida el esquema,
se optimizan los tipos y se guarda en Parquet para que las siguientes cargas
tomen segundos en vez de minutos.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "SAML-D.csv"
PARQUET = ROOT / "data" / "processed" / "saml_d.parquet"

# Esquema esperado según la página de Kaggle del dataset.
# Si tu CSV trae otros nombres, ajusta solo este diccionario.
EXPECTED_COLUMNS = [
    "Time",
    "Date",
    "Sender_account",
    "Receiver_account",
    "Amount",
    "Payment_currency",
    "Received_currency",
    "Sender_bank_location",
    "Receiver_bank_location",
    "Payment_type",
    "Is_laundering",
    "Laundering_type",
]

CATEGORICAL = [
    "Payment_currency",
    "Received_currency",
    "Sender_bank_location",
    "Receiver_bank_location",
    "Payment_type",
    "Laundering_type",
]

# Columnas que NO pueden entrar al modelo: describen la etiqueta.
# Laundering_type sale de la misma simulación que Is_laundering (fuga de información).
LEAKAGE_COLUMNS = ["Laundering_type"]
TARGET = "Is_laundering"


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if missing:
        raise ValueError(
            f"Faltan columnas: {missing}. Columnas encontradas: {list(df.columns)}. "
            "Ajusta EXPECTED_COLUMNS en src/data.py."
        )
    if extra:
        print(f"Aviso: columnas no esperadas (se conservan): {extra}")
    bad_target = set(df[TARGET].dropna().unique()) - {0, 1}
    if bad_target:
        raise ValueError(f"{TARGET} tiene valores distintos de 0/1: {bad_target}")


def _optimize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(
        df["Date"].astype(str) + " " + df["Time"].astype(str), errors="coerce"
    )
    n_bad = df["timestamp"].isna().sum()
    if n_bad:
        print(f"Aviso: {n_bad:,} filas con fecha/hora no interpretable")
    for c in CATEGORICAL:
        df[c] = df[c].astype("category")
    df["Amount"] = pd.to_numeric(df["Amount"], downcast="float")
    df[TARGET] = df[TARGET].astype("int8")
    df["Sender_account"] = pd.to_numeric(df["Sender_account"], downcast="integer")
    df["Receiver_account"] = pd.to_numeric(df["Receiver_account"], downcast="integer")
    return df.drop(columns=["Date", "Time"]).sort_values("timestamp").reset_index(drop=True)


def load(csv_path: Path = RAW_CSV, parquet_path: Path = PARQUET, refresh: bool = False) -> pd.DataFrame:
    """Devuelve el dataset limpio. Usa el Parquet en caché si existe."""
    if parquet_path.exists() and not refresh:
        return pd.read_parquet(parquet_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No encuentro {csv_path}. Descarga SAML-D desde Kaggle y colócalo ahí "
            "(ver README, sección 'Datos')."
        )
    df = pd.read_csv(csv_path)
    validate_schema(df)
    df = _optimize(df)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    return df


def add_basic_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores a nivel de transacción, sin mirar otras filas (sin riesgo de fuga)."""
    df = df.copy()
    df["cross_border"] = (
        df["Sender_bank_location"].astype(str) != df["Receiver_bank_location"].astype(str)
    ).astype("int8")
    df["currency_mismatch"] = (
        df["Payment_currency"].astype(str) != df["Received_currency"].astype(str)
    ).astype("int8")
    df["hour"] = df["timestamp"].dt.hour.astype("int8")
    df["weekday"] = df["timestamp"].dt.dayofweek.astype("int8")
    df["month"] = df["timestamp"].dt.to_period("M").astype(str)
    return df
