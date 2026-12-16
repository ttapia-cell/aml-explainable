"""Carga y validación del dataset SAML-D.

El CSV original (~9,5 millones de filas) se lee una vez, se valida el esquema,
se optimizan los tipos y se guarda en Parquet para que las siguientes cargas
tomen segundos en vez de minutos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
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


def _expand(values, codes) -> pd.Index:
    """Expande valores únicos por código de categoría. El código -1 (dato
    faltante) se convierte en NaT; take() a secas lo tomaría como 'el último
    valor' y escondería el faltante."""
    codes = np.asarray(codes)
    out = values.take(np.where(codes < 0, 0, codes))
    return out.where(codes >= 0)


def quality_report(df: pd.DataFrame) -> dict:
    """Controles de calidad básicos. Se imprimen; no se borra ninguna fila."""
    rep = {
        "filas": len(df),
        "etiqueta faltante": int(df[TARGET].isna().sum()),
        "monto faltante": int(df["Amount"].isna().sum()),
        "monto <= 0": int((df["Amount"] <= 0).sum()),
        "cuenta emisora faltante": int(df["Sender_account"].isna().sum()),
        "cuenta receptora faltante": int(df["Receiver_account"].isna().sum()),
        "filas duplicadas exactas": int(df.duplicated().sum()),
    }
    for k, v in rep.items():
        flag = "" if (k == "filas" or v == 0) else "  <-- revisar"
        print(f"{k:28s} {v:>12,}{flag}")
    return rep


def _optimize(df: pd.DataFrame) -> pd.DataFrame:
    # Date y Time llegan como categorías (pocos valores únicos). Se convierten
    # solo los valores únicos y luego se expanden por código: así no se crean
    # millones de cadenas de texto en memoria.
    date_vals = pd.DatetimeIndex(pd.to_datetime(df["Date"].cat.categories, errors="coerce"))
    time_vals = pd.TimedeltaIndex(pd.to_timedelta(df["Time"].cat.categories.astype(str),
                                                  errors="coerce"))
    dates = _expand(date_vals, df["Date"].cat.codes)
    times = _expand(time_vals, df["Time"].cat.codes)
    df["timestamp"] = dates + times
    n_bad = df["timestamp"].isna().sum()
    if n_bad:
        print(f"Aviso: {n_bad:,} filas con fecha/hora no interpretable")
    df = df.drop(columns=["Date", "Time"])
    df[TARGET] = df[TARGET].astype("int8")
    df["Sender_account"] = pd.to_numeric(df["Sender_account"], downcast="integer")
    df["Receiver_account"] = pd.to_numeric(df["Receiver_account"], downcast="integer")
    return df.sort_values("timestamp", kind="stable").reset_index(drop=True)


def load(csv_path: Path = RAW_CSV, parquet_path: Path = PARQUET, refresh: bool = False) -> pd.DataFrame:
    """Devuelve el dataset limpio. Usa el Parquet en caché si existe."""
    if parquet_path.exists() and not refresh:
        df = pd.read_parquet(parquet_path)
        expected = [c for c in EXPECTED_COLUMNS if c not in ("Date", "Time")] + ["timestamp"]
        missing = [c for c in expected if c not in df.columns]
        if missing:
            raise ValueError(f"El Parquet en caché no tiene {missing}. "
                             "Bórralo o usa load(refresh=True).")
        return df
    if not csv_path.exists():
        raise FileNotFoundError(
            f"No encuentro {csv_path}. Descarga SAML-D desde Kaggle y colócalo ahí "
            "(ver README, sección 'Datos')."
        )
    header = pd.read_csv(csv_path, nrows=0).columns
    missing = [c for c in EXPECTED_COLUMNS if c not in header]
    if missing:
        raise ValueError(
            f"Faltan columnas: {missing}. Columnas encontradas: {list(header)}. "
            "Ajusta EXPECTED_COLUMNS en src/data.py."
        )
    # Tipos definidos al leer: las columnas de texto entran directo como
    # categorías y los números en el tamaño mínimo. Reduce mucho la memoria.
    dtypes = {c: "category" for c in CATEGORICAL + ["Date", "Time"]}
    dtypes.update({"Amount": "float64", TARGET: "int8",
                   "Sender_account": "int64", "Receiver_account": "int64"})
    df = pd.read_csv(csv_path, dtype=dtypes)
    validate_schema(df)
    quality_report(df)
    df = _optimize(df)
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(parquet_path, index=False)
    return df


def add_basic_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Indicadores a nivel de transacción, sin mirar otras filas (sin riesgo de fuga)."""
    df = df.copy()
    df["cross_border"] = _differs(df["Sender_bank_location"], df["Receiver_bank_location"])
    df["currency_mismatch"] = _differs(df["Payment_currency"], df["Received_currency"])
    df["hour"] = df["timestamp"].dt.hour.astype("int8")
    df["weekday"] = df["timestamp"].dt.dayofweek.astype("int8")
    month = df["timestamp"].dt.to_period("M").astype("category")
    df["month"] = month.cat.rename_categories(month.cat.categories.astype(str))
    return df


def _differs(a: pd.Series, b: pd.Series) -> pd.Series:
    """Compara dos columnas categóricas por código, sin convertirlas a texto."""
    cats = a.cat.categories.union(b.cat.categories)
    a2 = a.cat.set_categories(cats).cat.codes
    b2 = b.cat.set_categories(cats).cat.codes
    return (a2 != b2).astype("int8")
