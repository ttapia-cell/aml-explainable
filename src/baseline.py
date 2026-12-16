"""Matriz de riesgo de línea base con los factores del GAFI, y métricas.

La matriz imita cómo un oficial de cumplimiento calificaría una operación:
cada factor recibe un nivel (1 bajo, 2 medio, 3 alto) con reglas explícitas,
y el puntaje es la suma ponderada de los niveles.

Factores (Recomendación 1 del GAFI) y su aproximación en SAML-D:
- Cliente:            antigüedad de la cuenta emisora (único atributo de cliente
                      derivable; SAML-D no trae PEP, actividad ni nacionalidad).
- Producto / canal:   tipo de pago. En SAML-D ambos salen de la misma columna,
                      por eso se tratan como un solo factor.
- Área geográfica:    lista gris del GAFI vigente al inicio del período del
                      dataset (24-feb-2023), fuente externa a los datos.
- Transaccionalidad:  monto y frecuencia frente a percentiles del período de
                      entrenamiento.

Ninguna regla usa la etiqueta Is_laundering: los niveles se fijan a priori.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

FACTORS = ["f_cliente", "f_producto_canal", "f_geografia", "f_transaccionalidad"]

# Países de SAML-D presentes en la lista gris del GAFI del 24-feb-2023
# (fatf-gafi.org, "Jurisdictions under Increased Monitoring - 24 February 2023").
FATF_GREY_FEB2023 = {"Albania", "Nigeria", "Turkey", "UAE"}

PRODUCT_LEVEL = {
    "Cash Deposit": 3, "Cash Withdrawal": 3,  # efectivo: alto
    "Cross-border": 2,                         # transferencia internacional: medio
    "ACH": 1, "Credit card": 1, "Debit card": 1, "Cheque": 1,
}

EQUAL_WEIGHTS = np.array([0.25, 0.25, 0.25, 0.25])


def score_factors(df: pd.DataFrame, feats: pd.DataFrame, train_mask: pd.Series,
                  high_risk: set[str] = FATF_GREY_FEB2023) -> pd.DataFrame:
    """Devuelve un DataFrame con el nivel 1-3 de cada factor por transacción."""
    out = pd.DataFrame(index=df.index)

    d = feats["s_days_since_first"]
    out["f_cliente"] = np.select([d < 30, d < 90], [3, 2], 1).astype("int8")

    out["f_producto_canal"] = (df["Payment_type"].astype(str).map(PRODUCT_LEVEL)
                               .fillna(1).astype("int8"))

    snd = df["Sender_bank_location"].astype(str)
    rcv = df["Receiver_bank_location"].astype(str)
    listed = snd.isin(high_risk) | rcv.isin(high_risk)
    out["f_geografia"] = np.select([listed, snd != rcv], [3, 2], 1).astype("int8")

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
    """Alto / medio / bajo sobre la escala 1-3, como exige la norma."""
    return np.select([score >= 2.34, score >= 1.67], ["alto", "medio"], "bajo")


# ---------- Métricas ----------

def pr_auc(y, score) -> float:
    return float(average_precision_score(y, score))


def select_top_k(score, day, k: int = 100, seed: int = 0) -> np.ndarray:
    """Máscara de las k transacciones de mayor puntaje de cada día (las alertas
    que el equipo alcanzaría a revisar). Los empates se rompen al azar con
    semilla fija: una matriz con pocos valores posibles genera muchos empates,
    y ese es justamente uno de sus límites."""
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
    """Exhaustividad y precisión de revisar k alertas por día."""
    y = np.asarray(y)
    sel = select_top_k(score, day, k)
    return {f"recall@{k}/día": float(y[sel].sum() / y.sum()),
            f"precisión@{k}/día": float(y[sel].mean())}


def fit_data_weights(levels_train: pd.DataFrame, y_train) -> np.ndarray:
    """Pesos de la matriz aprendidos por regresión logística (coeficientes
    positivos normalizados a 1). Se ajusta solo con entrenamiento."""
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=1000).fit(levels_train[FACTORS], y_train)
    coef = np.clip(lr.coef_[0], 0, None)
    return coef / coef.sum() if coef.sum() > 0 else EQUAL_WEIGHTS


def n_distinct_scores(score) -> int:
    return int(np.unique(np.round(score, 6)).size)


def sensitivity(levels: pd.DataFrame, y, day, n: int = 300, k: int = 100, seed: int = 42):
    """Pesos aleatorios Dirichlet(1,1,1,1): cuánto cambia el desempeño de la matriz
    según cómo se repartan los pesos entre los cuatro factores."""
    rng = np.random.default_rng(seed)
    W = rng.dirichlet(np.ones(len(FACTORS)), size=n)
    rows = []
    for w in W:
        s = matrix_score(levels, w)
        rows.append({**dict(zip(FACTORS, w)),
                     "pr_auc": pr_auc(y, s),
                     "recall_at_k": recall_at_budget(y, s, day, k)})
    return pd.DataFrame(rows)
