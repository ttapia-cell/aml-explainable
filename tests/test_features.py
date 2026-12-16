"""Pruebas de las variables por cuenta.

Uso: python -m pytest tests/  (o simplemente: python tests/test_features.py)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import _expand  # noqa: E402
from src.features import build_features, build_from_parquet, load_features  # noqa: E402


def _toy():
    ts = pd.to_datetime([
        "2023-01-01 10:00", "2023-01-02 10:00", "2023-01-05 10:00",
        "2023-01-20 10:00", "2023-01-02 11:00", "2023-03-01 10:00",
        # tres envíos simultáneos de la cuenta 3 a destinatarios distintos
        "2023-01-10 09:00", "2023-01-10 09:00", "2023-01-10 09:00",
    ])
    return pd.DataFrame({
        "timestamp": ts,
        "Sender_account": [1, 1, 1, 1, 2, 1, 3, 3, 3],
        "Receiver_account": [9, 8, 9, 7, 1, 9, 4, 5, 6],
        "Amount": [100., 200., 300., 400., 50., 500., 10., 20., 30.],
        "Payment_type": pd.Categorical(["Cash Deposit", "ACH", "ACH", "Cross-border",
                                        "ACH", "ACH", "ACH", "ACH", "ACH"]),
        "Sender_bank_location": pd.Categorical(["UK"] * 9),
        "Receiver_bank_location": pd.Categorical(["UK", "UK", "UK", "UAE", "UK",
                                                  "UK", "UK", "UK", "UK"]),
    })


def test_solo_pasado():
    f = build_features(_toy())
    # 20-ene, cuenta 1: antes hubo 3 operaciones en 30 días a {9, 8}
    assert f.loc[3, "s_n_tx_30d"] == 3
    assert f.loc[3, "s_n_tx_7d"] == 0
    assert f.loc[3, "s_new_receivers_30d"] == 2
    assert f.loc[3, "s_n_receivers_total"] == 2
    # 1-mar: ventana de 30 días vacía; destinatarios previos {9, 8, 7}
    assert f.loc[5, "s_n_tx_30d"] == 0
    assert f.loc[5, "s_n_receivers_total"] == 3


def test_simultaneas_no_se_cuentan_entre_si():
    f = build_features(_toy())
    for i in (6, 7, 8):
        assert f.loc[i, "s_n_tx_7d"] == 0
        assert f.loc[i, "s_new_receivers_30d"] == 0
        assert f.loc[i, "s_n_receivers_total"] == 0, f"fila {i}"


def test_invariancia_al_futuro():
    """Calcular con el dataset completo o truncado en una fecha debe dar lo mismo
    para las transacciones anteriores a esa fecha."""
    df = _toy()
    full = build_features(df)
    for cut in ["2023-01-03", "2023-01-10 09:00", "2023-01-21"]:
        past = df[df["timestamp"] < pd.Timestamp(cut)]
        part = build_features(past.reset_index(drop=True))
        pd.testing.assert_frame_equal(part.reset_index(drop=True),
                                      full.loc[past.index].reset_index(drop=True))


def test_alineacion_detecta_desorden():
    df = _toy().sort_values("timestamp", kind="stable").reset_index(drop=True)
    with tempfile.TemporaryDirectory() as d:
        src, dst = Path(d) / "s.parquet", Path(d) / "f.parquet"
        df.to_parquet(src, index=False)
        build_from_parquet(src, dst)
        ok = load_features(df, dst)
        assert len(ok) == len(df)
        shuffled = df.sample(frac=1, random_state=0).reset_index(drop=True)
        try:
            load_features(shuffled, dst)
        except ValueError:
            pass
        else:
            raise AssertionError("no detectó filas desalineadas")


def test_fecha_faltante_no_se_rellena():
    vals = pd.DatetimeIndex(pd.to_datetime(["2023-01-01", "2023-01-02"]))
    out = _expand(vals, np.array([0, -1, 1]))
    assert pd.isna(out[1]) and out[2] == pd.Timestamp("2023-01-02")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
