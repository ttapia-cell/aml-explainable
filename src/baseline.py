"""Matriz de riesgo simplificada (línea base) y métricas.

Es una matriz de diseño propio, inspirada en el enfoque basado en riesgos de la
Recomendación 1 del GAFI. No es una metodología exigida por el GAFI ni por la
norma ecuatoriana: ninguna de las dos fija factores, escalas, umbrales ni pesos.
Representa una forma común de puntuar riesgo: cada factor recibe un nivel
(1 bajo, 2 medio, 3 alto) con reglas explícitas y el puntaje es la suma
ponderada de los niveles.

Factores y su aproximación en SAML-D:
- Cliente:            antigüedad de la cuenta emisora dentro del dataset (único
                      atributo de cliente derivable; SAML-D no trae PEP,
                      actividad ni nacionalidad).
- Producto / canal:   tipo de pago. En SAML-D ambos salen de la misma columna,
                      por eso se tratan como un solo factor.
- Área geográfica:    lista de jurisdicciones bajo monitoreo reforzado del GAFI
                      ("lista gris") VIGENTE EN LA FECHA de cada transacción.
- Transaccionalidad:  monto y frecuencia frente a percentiles del período de
                      entrenamiento.

Ninguna regla usa la etiqueta Is_laundering: los niveles se fijan a priori.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score

FACTORS = ["f_cliente", "f_producto_canal", "f_geografia", "f_transaccionalidad"]

# Países que aparecen en SAML-D y estaban en la lista gris del GAFI, por fecha
# de vigencia (fatf-gafi.org, "Jurisdictions under Increased Monitoring"):
# - 17-jun-2022: incluía Albania, Marruecos, Pakistán, Türkiye y Emiratos.
# - 21-oct-2022: sale Pakistán.
# - 24-feb-2023: sale Marruecos, entra Nigeria.
# - 23-jun-2023: sin cambios para estos países (el dataset termina en ago-2023).
FATF_GREY_LISTS = [
    (pd.Timestamp("2022-06-17"), {"Albania", "Morocco", "Pakistan", "Turkey", "UAE"}),
    (pd.Timestamp("2022-10-21"), {"Albania", "Morocco", "Turkey", "UAE"}),
    (pd.Timestamp("2023-02-24"), {"Albania", "Nigeria", "Turkey", "UAE"}),
    (pd.Timestamp("2023-06-23"), {"Albania", "Nigeria", "Turkey", "UAE"}),
]

PRODUCT_LEVEL = {
    "Cash Deposit": 3, "Cash Withdrawal": 3,  # efectivo: alto
    "Cross-border": 2,                         # transferencia internacional: medio
    "ACH": 1, "Credit card": 1, "Debit card": 1, "Cheque": 1,
}

EQUAL_WEIGHTS = np.array([0.25, 0.25, 0.25, 0.25])


def grey_listed(country: pd.Series, ts: pd.Series) -> np.ndarray:
    """True si el país estaba en la lista gris vigente en la fecha de la transacción."""
    country = country.astype(str).to_numpy()
    ts = ts.to_numpy()
    out = np.zeros(len(country), dtype=bool)
    starts = [s for s, _ in FATF_GREY_LISTS] + [pd.Timestamp.max]
    for (start, listed), end in zip(FATF_GREY_LISTS, starts[1:]):
        in_period = (ts >= np.datetime64(start)) & (ts < np.datetime64(end))
        out |= in_period & np.isin(country, list(listed))
    return out


def score_factors(df: pd.DataFrame, feats: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """Devuelve un DataFrame con el nivel 1-3 de cada factor por transacción."""
    out = pd.DataFrame(index=df.index)

    d = feats["s_days_since_first"]
    out["f_cliente"] = np.select([d < 30, d < 90], [3, 2], 1).astype("int8")

    out["f_producto_canal"] = (df["Payment_type"].astype(str).map(PRODUCT_LEVEL)
                               .fillna(1).astype("int8"))

    snd = df["Sender_bank_location"].astype(str)
    rcv = df["Receiver_bank_location"].astype(str)
    listed = grey_listed(snd, df["timestamp"]) | grey_listed(rcv, df["timestamp"])
    out["f_geografia"] = np.select([listed, (snd != rcv).to_numpy()], [3, 2], 1).astype("int8")

    # Umbrales calculados solo con el período de entrenamiento
    amt, freq = df["Amount"], feats["s_n_tx_7d"]
    a75, a95 = amt[train_mask].quantile([0.75, 0.95])
    f75, f95 = freq[train_mask].quantile([0.75, 0.95])
    lvl_amt = np.select([amt >= a95, amt >= a75], [3, 2], 1)
    lvl_freq = np.select([freq >= f95, freq >= f75], [3, 2], 1)
    out["f_transaccionalidad"] = np.maximum(lvl_amt, lvl_freq).astype("int8")
    return out


def matrix_score(levels: pd.DataFrame, weights=EQUAL_WEIGHTS) -> np.ndarray:
    return levels[FACTORS].to_numpy(dtype="float32") @ np.asarray(weights, dtype="float32")


def risk_category(score: np.ndarray) -> np.ndarray:
    """Alto / medio / bajo: la escala 1-3 dividida en tercios. Los cortes (1,67 y
    2,34) son una convención de este proyecto, no un requisito normativo."""
    return np.select([score >= 2.34, score >= 1.67], ["alto", "medio"], "bajo")


# ---------- Métricas ----------

def average_precision(y, score) -> float:
    """Average Precision (AP) de scikit-learn: resume la curva precisión-
    exhaustividad sin interpolar. No es idéntica al 'aucpr' que XGBoost usa
    para la parada temprana."""
    return float(average_precision_score(y, score))


pr_auc = average_precision  # nombre anterior, se mantiene por compatibilidad


def select_top_k(score, day, k: int = 100, seed: int = 0) -> np.ndarray:
    """Máscara de las k transacciones de mayor puntaje de cada día.

    Supone un proceso EN LOTE AL CIERRE DEL DÍA: se puntúan todas las operaciones
    del día y se envían a revisión las k más altas. No representa alertas en
    tiempo real. Los empates se rompen al azar con semilla fija: una matriz con
    pocos valores posibles genera muchos empates, y ese es uno de sus límites."""
    n = len(score)
    noise = np.random.default_rng(seed).random(n)
    day_codes = pd.factorize(np.asarray(day))[0]
    order = np.lexsort((noise, -np.asarray(score, dtype="float64"), day_codes))
    d_sorted = day_codes[order]
    starts = np.r_[0, np.flatnonzero(np.diff(d_sorted)) + 1]
    rank = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
    mask = np.zeros(n, dtype=bool)
    mask[order[rank < k]] = True
    return mask


def recall_at_budget(y, score, day, k: int = 100, seed: int = 0) -> float:
    """Exhaustividad si el equipo revisa solo las k alertas de mayor puntaje por día."""
    y = np.asarray(y)
    total = y.sum()
    sel = select_top_k(score, day, k, seed)
    return float(y[sel].sum() / total) if total else float("nan")


def alert_stats(y, score, day, k: int = 100) -> dict:
    """Exhaustividad y precisión de revisar k alertas por día (proceso en lote diario)."""
    y = np.asarray(y)
    sel = select_top_k(score, day, k)
    return {f"recall@{k}/día": float(y[sel].sum() / y.sum()),
            f"precisión@{k}/día": float(y[sel].mean())}


def fit_data_weights(levels_train: pd.DataFrame, y_train, strict: bool = False) -> np.ndarray:
    """Pesos de la matriz por regresión logística RESTRINGIDA a pesos no negativos.

    Se optimiza directamente la verosimilitud con la restricción w >= 0 (el
    intercepto es libre) y luego se normaliza a suma 1. Normalizar no cambia el
    orden de las transacciones, así que el ranking de la matriz es exactamente
    el de esa regresión restringida. Se ajusta solo con entrenamiento. Como los
    niveles son discretos, se agrupa por combinación de niveles (máximo 81)."""
    X = levels_train[FACTORS].to_numpy(dtype=float)
    y = np.asarray(y_train, dtype=float)
    combos, inv = np.unique(X, axis=0, return_inverse=True)
    n = np.bincount(inv.ravel(), minlength=len(combos)).astype(float)
    pos = np.bincount(inv.ravel(), weights=y, minlength=len(combos))

    def nll(theta):
        z = theta[0] + combos @ theta[1:]
        return float(np.sum(n * np.logaddexp(0, z) - pos * z))

    def grad(theta):
        z = theta[0] + combos @ theta[1:]
        r = n / (1 + np.exp(-z)) - pos
        return np.r_[r.sum(), combos.T @ r]

    p0 = pos.sum() / n.sum()
    theta0 = np.r_[np.log(p0 / (1 - p0)), np.zeros(len(FACTORS))]
    bounds = [(None, None)] + [(0, None)] * len(FACTORS)
    res = minimize(nll, theta0, jac=grad, method="L-BFGS-B", bounds=bounds)
    if not res.success:
        if strict:
            raise RuntimeError(f"fit_data_weights no convergió: {res.message}")
        import warnings
        warnings.warn(f"fit_data_weights no convergió: {res.message}")
    w = np.clip(res.x[1:], 0, None)
    return w / w.sum() if w.sum() > 0 else EQUAL_WEIGHTS


def n_distinct_scores(score) -> int:
    return int(np.unique(np.round(score, 6)).size)


def sensitivity(levels: pd.DataFrame, y, day, n: int = 300, k: int = 100, seed: int = 42):
    """Pesos aleatorios Dirichlet(1,1,1,1): cuánto cambia el desempeño de la matriz
    según cómo se repartan los pesos entre los cuatro factores. Este muestreo casi
    nunca produce pesos exactamente cero (no explora los bordes)."""
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(FACTORS)), size=n)
    rows = []
    for w in W:
        s = matrix_score(levels, w)
        rows.append({**dict(zip(FACTORS, w)),
                     "ap": average_precision(y, s),
                     "recall_at_k": recall_at_budget(y, s, day, k)})
    return pd.DataFrame(rows)
