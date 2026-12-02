"""Variables por cuenta calculadas SOLO con transacciones anteriores.

Regla anti-fuga: para cada transacción, las ventanas miran hacia atrás y
excluyen la propia transacción (closed="left"). Nada del futuro entra.

Se usa polars porque calcula ventanas móviles por cuenta sobre 9,5 millones
de filas con mucha menos memoria y tiempo que pandas.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.parquet"

CASH_TYPES = ["Cash Deposit", "Cash Withdrawal"]

# Variables que produce este módulo (las usa el cuaderno 03)
SENDER_FEATURES = [
    "s_n_tx_7d", "s_n_tx_30d", "s_amt_sum_30d", "s_amt_mean_30d",
    "s_n_receivers_30d", "s_cash_share_30d", "s_cross_share_30d",
    "s_days_since_first", "amt_vs_profile",
]
RECEIVER_FEATURES = ["r_n_tx_7d", "r_n_senders_30d"]


def _rolling_by(df: pl.DataFrame, key: str, aggs: list[pl.Expr]) -> pl.DataFrame:
    """Ventanas pasadas por cuenta. Devuelve las agregaciones en el orden de row_id."""
    d = df.sort([key, "timestamp", "row_id"])
    out = []
    for period, exprs in _group_by_period(aggs):
        r = d.rolling(index_column="timestamp", period=period, group_by=key,
                      closed="left").agg(exprs)
        out.append(r.drop([key, "timestamp"]))
    res = pl.concat([d.select("row_id")] + out, how="horizontal")
    return res.sort("row_id")


def _group_by_period(aggs):
    groups: dict[str, list[pl.Expr]] = {}
    for period, expr in aggs:
        groups.setdefault(period, []).append(expr)
    return groups.items()


def build_features(df_pd: pd.DataFrame) -> pd.DataFrame:
    """Recibe el DataFrame de src.data.load() y devuelve las variables nuevas,
    alineadas fila a fila con la entrada."""
    df = pl.from_pandas(
        df_pd[["timestamp", "Sender_account", "Receiver_account", "Amount",
               "Payment_type", "Sender_bank_location", "Receiver_bank_location"]]
        .assign(row_id=range(len(df_pd)))
    ).with_columns(
        pl.col("Payment_type").cast(pl.Utf8).is_in(CASH_TYPES).cast(pl.Int8).alias("is_cash"),
        (pl.col("Sender_bank_location").cast(pl.Utf8)
         != pl.col("Receiver_bank_location").cast(pl.Utf8)).cast(pl.Int8).alias("is_cross"),
    )

    sender = _rolling_by(df, "Sender_account", [
        ("7d", pl.len().alias("s_n_tx_7d")),
        ("30d", pl.len().alias("s_n_tx_30d")),
        ("30d", pl.col("Amount").sum().alias("s_amt_sum_30d")),
        ("30d", pl.col("Amount").mean().alias("s_amt_mean_30d")),
        ("30d", pl.col("Receiver_account").n_unique().alias("s_n_receivers_30d")),
        ("30d", pl.col("is_cash").mean().alias("s_cash_share_30d")),
        ("30d", pl.col("is_cross").mean().alias("s_cross_share_30d")),
    ])
    receiver = _rolling_by(df, "Receiver_account", [
        ("7d", pl.len().alias("r_n_tx_7d")),
        ("30d", pl.col("Sender_account").n_unique().alias("r_n_senders_30d")),
    ])

    # Antigüedad de la cuenta emisora dentro del dataset (proxy de "cliente nuevo")
    first_seen = df.select(
        "row_id",
        ((pl.col("timestamp") - pl.col("timestamp").min().over("Sender_account"))
         .dt.total_seconds() / 86_400).cast(pl.Float32).alias("s_days_since_first"),
    ).sort("row_id")

    out = (sender.join(receiver, on="row_id").join(first_seen, on="row_id").sort("row_id"))
    out = out.with_columns(
        # Desvío respecto del perfil propio: monto actual / promedio de sus 30 días previos
        (pl.Series(df_pd["Amount"].to_numpy()) / pl.col("s_amt_mean_30d")).alias("amt_vs_profile"),
        # Sin historia previa = 0 transacciones (no nulo)
        pl.col(["s_n_tx_7d", "s_n_tx_30d", "s_n_receivers_30d",
                "r_n_tx_7d", "r_n_senders_30d"]).fill_null(0),
        pl.col("s_amt_sum_30d").fill_null(0.0),
    )
    res = out.drop("row_id").to_pandas()
    for c in res.columns:
        if res[c].dtype == "float64":
            res[c] = res[c].astype("float32")
        elif res[c].dtype in ("int64", "uint32", "uint64", "int32"):
            res[c] = res[c].astype("int32")
    res.index = df_pd.index
    return res
