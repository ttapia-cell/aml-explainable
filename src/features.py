"""Variables por cuenta calculadas SOLO con transacciones anteriores.

Regla anti-fuga: para cada transacción, las ventanas miran hacia atrás y
excluyen la propia transacción (closed="left"). Nada del futuro entra.

Eficiencia: se usan las funciones de ventana optimizadas de polars
(rolling_sum_by), que recorren cada cuenta una sola vez. "Destinatarios nuevos
en 30 días" se calcula marcando la primera vez que aparece cada par
emisor-receptor y sumando esas marcas en la ventana, en lugar de contar
distintos en cada ventana (que es lento en cuentas con miles de operaciones).
"""
from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "processed" / "features.parquet"
MANIFEST = FEATURES.with_name("features.manifest.json")

CASH_TYPES = ["Cash Deposit", "Cash Withdrawal"]

ALL_FEATURES = [
    "s_n_tx_7d",            # transacciones previas de la cuenta emisora, 7 días
    "s_n_tx_30d",           # ídem, 30 días
    "s_amt_sum_30d",        # monto enviado en 30 días previos
    "s_amt_mean_30d",       # monto promedio en 30 días previos
    "s_new_receivers_30d",  # destinatarios nuevos en 30 días previos
    "s_n_receivers_total",  # destinatarios distintos desde que aparece la cuenta
    "s_cash_share_30d",     # proporción de operaciones en efectivo, 30 días previos
    "s_cross_share_30d",    # proporción transfronteriza, 30 días previos
    "s_days_since_first",   # días desde la primera operación de la cuenta (proxy de cliente nuevo)
    "r_n_tx_7d",            # operaciones previas recibidas por la cuenta receptora, 7 días
    "r_new_senders_30d",    # emisores nuevos hacia la cuenta receptora, 30 días previos
    "amt_vs_profile",       # monto actual / promedio propio de 30 días (perfil transaccional)
]


def _win(col: str, period: str, key: str) -> pl.Expr:
    return (pl.col(col).rolling_sum_by("timestamp", window_size=period, closed="left")
            .over(key))


def build_features(df_pd: pd.DataFrame) -> pd.DataFrame:
    """Recibe el DataFrame de src.data.load() y devuelve las variables nuevas,
    alineadas fila a fila con la entrada. (Para el dataset completo conviene
    build_from_parquet, que usa mucha menos memoria.)"""
    snd_loc = df_pd["Sender_bank_location"]
    rcv_loc = df_pd["Receiver_bank_location"]
    cats = snd_loc.cat.categories.union(rcv_loc.cat.categories)
    cross = (snd_loc.cat.set_categories(cats).cat.codes.to_numpy()
             != rcv_loc.cat.set_categories(cats).cat.codes.to_numpy())
    base = pl.DataFrame({
        "row_id": np.arange(len(df_pd), dtype=np.int32),
        "timestamp": df_pd["timestamp"].to_numpy(),
        "s": df_pd["Sender_account"].to_numpy(),
        "r": df_pd["Receiver_account"].to_numpy(),
        "amt": df_pd["Amount"].to_numpy().astype(np.float32),
        "one": np.ones(len(df_pd), dtype=np.int32),
        "cash": df_pd["Payment_type"].astype(str).isin(CASH_TYPES).to_numpy().astype(np.int32),
        "cross": cross.astype(np.int32),
    })
    del cross
    res = _compute(base).drop("row_id").to_pandas()
    res.index = df_pd.index
    return res


KEY_COLUMNS = {"_timestamp": "timestamp", "_sender": "Sender_account",
               "_receiver": "Receiver_account", "_amount": "Amount"}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while b := fh.read(chunk):
            h.update(b)
    return h.hexdigest()


def code_sha256() -> str:
    """Huella del código que calcula las variables (este archivo)."""
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def expected_manifest(src: Path) -> dict:
    return {"fuente_sha256": sha256_file(src), "codigo_sha256": code_sha256()}


def features_up_to_date(src: Path, dst: Path = FEATURES) -> bool:
    """True si dst existe y fue calculado con el mismo dataset fuente y el mismo código."""
    man = dst.with_name("features.manifest.json")
    if not (dst.exists() and man.exists()):
        return False
    saved = json.loads(man.read_text())
    return all(saved.get(k) == v for k, v in expected_manifest(src).items())


def load_features(df: pd.DataFrame, path: Path = FEATURES, src: Path | None = None) -> pd.DataFrame:
    """Lee las variables guardadas y verifica:
    1. que fueron calculadas con el dataset fuente y el código actuales (manifiesto con
       huellas SHA-256; cubre columnas que no están en la llave, como el tipo de pago);
    2. que cada fila corresponde a la misma transacción de df (fecha, emisor, receptor
       y monto exacto).
    Si algo no coincide, se detiene en vez de asignar variables equivocadas."""
    if src is not None and not features_up_to_date(src, path):
        raise ValueError(f"{path.name} no corresponde al dataset o al código actual "
                         "(o no tiene manifiesto). Corre: python -m src.build_features")
    f = pd.read_parquet(path)
    missing = [k for k in KEY_COLUMNS if k not in f.columns]
    if missing:
        raise ValueError(f"{path.name} no tiene columnas de control {missing}: es de una "
                         "versión anterior. Bórralo y vuelve a correr src.build_features.")
    if len(f) != len(df):
        raise ValueError(f"{path.name} tiene {len(f):,} filas y el dataset {len(df):,}. "
                         "Bórralo y vuelve a calcular las variables.")
    for k, col in KEY_COLUMNS.items():
        if not np.array_equal(f[k].to_numpy(), df[col].to_numpy()):
            raise ValueError(f"Las variables no están alineadas con el dataset ({col}). "
                             f"Borra {path.name} y vuelve a calcularlas.")
    out = f[ALL_FEATURES]
    out.index = df.index
    return out


def build_from_parquet(src: Path, dst: Path = FEATURES) -> None:
    """Lee el Parquet de src.data directamente con polars (sin pandas), calcula
    las variables y las guarda en dst, en el mismo orden de filas, junto con
    columnas de control (fecha, emisor, receptor, monto) para verificar la alineación."""
    base = (pl.scan_parquet(src)
            .select(
                pl.int_range(pl.len(), dtype=pl.Int32).alias("row_id"),
                "timestamp",
                pl.col("Sender_account").alias("s"),
                pl.col("Receiver_account").alias("r"),
                pl.col("Amount").cast(pl.Float32).alias("amt"),
                pl.lit(1, dtype=pl.Int32).alias("one"),
                pl.col("Payment_type").cast(pl.Utf8).is_in(CASH_TYPES).cast(pl.Int32).alias("cash"),
                (pl.col("Sender_bank_location").cast(pl.Utf8)
                 != pl.col("Receiver_bank_location").cast(pl.Utf8)).cast(pl.Int32).alias("cross"),
            ).collect())
    keys = (pl.scan_parquet(src)
            .select(pl.int_range(pl.len(), dtype=pl.Int32).alias("row_id"),
                    pl.col("timestamp").alias("_timestamp"),
                    pl.col("Sender_account").alias("_sender"),
                    pl.col("Receiver_account").alias("_receiver"),
                    pl.col("Amount").alias("_amount"))
            .collect())
    out = _compute(base)
    del base
    gc.collect()
    out = out.join(keys, on="row_id").sort("row_id").drop("row_id")
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(dst)
    man = {**expected_manifest(src), "filas": out.height, "variables": ALL_FEATURES}
    dst.with_name("features.manifest.json").write_text(json.dumps(man, indent=2))


def _compute(base: pl.DataFrame) -> pl.DataFrame:
    """Calcula las variables. Devuelve una fila por transacción, en orden de row_id."""
    lf = base.lazy()

    # Primera aparición de cada par (para "nuevos" destinatarios / emisores)
    base = lf.sort(["timestamp", "row_id"]).with_columns(
        (pl.int_range(pl.len()).over(["s", "r"]) == 0).cast(pl.Int32).alias("new_pair"),
    ).collect()
    lf = base.lazy()
    del base

    sender = (lf.sort(["s", "timestamp", "row_id"]).with_columns(
        (pl.col("new_pair").cum_sum().over("s") - pl.col("new_pair")).alias("_cs_before"),
    ).select(
        "row_id",
        _win("one", "7d", "s").alias("s_n_tx_7d"),
        _win("one", "30d", "s").alias("s_n_tx_30d"),
        _win("amt", "30d", "s").alias("s_amt_sum_30d"),
        _win("cash", "30d", "s").alias("_cash30"),
        _win("cross", "30d", "s").alias("_cross30"),
        _win("new_pair", "30d", "s").alias("s_new_receivers_30d"),
        # Destinatarios distintos con fecha ESTRICTAMENTE anterior: dentro de un
        # mismo segundo se toma el valor de la primera fila, así las transacciones
        # simultáneas no se cuentan entre sí (misma regla que las ventanas).
        pl.col("_cs_before").min().over(["s", "timestamp"]).alias("s_n_receivers_total"),
        ((pl.col("timestamp") - pl.col("timestamp").min().over("s")).dt.total_seconds()
         / 86_400).cast(pl.Float32).alias("s_days_since_first"),
    ).collect())

    receiver = (lf.sort(["r", "timestamp", "row_id"]).select(
        "row_id",
        _win("one", "7d", "r").alias("r_n_tx_7d"),
        _win("new_pair", "30d", "r").alias("r_new_senders_30d"),
    ).collect())

    amount = lf.select("row_id", "amt").collect()
    del lf
    gc.collect()

    n30 = pl.col("s_n_tx_30d")
    out = (sender.join(receiver, on="row_id").join(amount, on="row_id").sort("row_id")
           .with_columns(
               pl.col(["s_n_tx_7d", "s_n_tx_30d", "s_new_receivers_30d", "s_n_receivers_total",
                       "r_n_tx_7d", "r_new_senders_30d"]).fill_null(0).cast(pl.Int32),
               pl.col("s_amt_sum_30d").fill_null(0).cast(pl.Float32),
           ).with_columns(
               pl.when(n30 > 0).then(pl.col("s_amt_sum_30d") / n30).cast(pl.Float32).alias("s_amt_mean_30d"),
               pl.when(n30 > 0).then(pl.col("_cash30") / n30).cast(pl.Float32).alias("s_cash_share_30d"),
               pl.when(n30 > 0).then(pl.col("_cross30") / n30).cast(pl.Float32).alias("s_cross_share_30d"),
           ).with_columns(
               (pl.col("amt") / pl.col("s_amt_mean_30d")).cast(pl.Float32).alias("amt_vs_profile"),
           ).select(["row_id"] + ALL_FEATURES))
    del sender, receiver, amount
    gc.collect()
    return out
