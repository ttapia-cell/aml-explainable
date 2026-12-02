"""Genera un CSV falso con el mismo esquema que SAML-D.

Sirve solo para comprobar que el código corre de punta a punta sin descargar
el dataset real. Los valores NO tienen ningún significado.

Uso:  python tests/make_sample.py  ->  data/raw/SAML-D.csv (20.000 filas)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(42)
n = 20_000

locations = ["UK", "UAE", "Spain", "Turkey", "Mexico", "Nigeria", "Morocco", "Albania"]
currencies = ["UK pounds", "Euro", "Dirham", "Turkish lira", "Mexican Peso", "Naira"]
pay_types = ["Credit card", "Debit card", "Cash Deposit", "Cash Withdrawal",
             "Cheque", "ACH", "Cross-border"]
normal_types = ["Normal_Small_Fan_Out", "Normal_Fan_In", "Normal_Group", "Normal_Cash_Deposits"]
susp_types = ["Structuring", "Layered_Fan_Out", "Smurfing", "Cash_Withdrawal", "Deposit-Send"]

dates = pd.Timestamp("2022-10-07") + pd.to_timedelta(rng.integers(0, 320, n), unit="D")
secs = rng.integers(0, 86_400, n)
y = (rng.random(n) < 0.01).astype(int)  # 1% para que el ejemplo tenga positivos

df = pd.DataFrame({
    "Time": pd.to_datetime(secs, unit="s").strftime("%H:%M:%S"),
    "Date": dates.strftime("%Y-%m-%d"),
    "Sender_account": rng.integers(1_000_000, 1_005_000, n),
    "Receiver_account": rng.integers(1_000_000, 1_005_000, n),
    "Amount": np.round(rng.lognormal(8, 1.2, n) * (1 + y * 0.8), 2),
    "Payment_currency": rng.choice(currencies, n, p=[.7, .1, .05, .05, .05, .05]),
    "Received_currency": rng.choice(currencies, n, p=[.7, .1, .05, .05, .05, .05]),
    "Sender_bank_location": rng.choice(locations, n, p=[.8, .04, .04, .03, .03, .02, .02, .02]),
    "Receiver_bank_location": rng.choice(locations, n, p=[.8, .04, .04, .03, .03, .02, .02, .02]),
    "Payment_type": rng.choice(pay_types, n),
    "Is_laundering": y,
})
df["Laundering_type"] = np.where(y == 1, rng.choice(susp_types, n), rng.choice(normal_types, n))

out = ROOT / "data" / "raw" / "SAML-D.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(out, index=False)
print(f"Muestra sintética escrita en {out} ({n:,} filas)")
