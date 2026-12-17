"""Herramientas del cuaderno 03b (controles de validez).

- Cortes temporales del 03b: calentamiento, ajuste, parada temprana, evaluación.
- Corridas de XGBoost con caché en disco: si el kernel se reinicia, lo ya
  calculado no se repite.
- Métricas con bootstrap por bloques de días, calculadas sin reordenar los datos
  en cada réplica (AP ponderado sobre un orden fijo).
- Distribución nula por permutación de etiquetas de evaluación.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from collections import OrderedDict
import numpy as np
import pandas as pd
import xgboost as xgb

from src import model as M

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "processed" / "03b"

# ---------------- Cortes temporales del 03b ----------------
DATA_START = pd.Timestamp("2022-10-07")
FIT_END = pd.Timestamp("2023-05-01")    # ajuste: fin de calentamiento a 30-abr
ES_END = pd.Timestamp("2023-06-01")     # parada temprana: mayo
EVAL_END = pd.Timestamp("2023-07-01")   # evaluación de los controles: junio
# julio y agosto (prueba) NO se usan en el 03b


def masks(ts: pd.Series, warmup_days: int = 30) -> dict:
    t = ts.to_numpy()
    fit_start = np.datetime64(DATA_START + pd.Timedelta(days=warmup_days))
    return {
        "fit": (t >= fit_start) & (t < np.datetime64(FIT_END)),
        "es": (t >= np.datetime64(FIT_END)) & (t < np.datetime64(ES_END)),
        "eval": (t >= np.datetime64(ES_END)) & (t < np.datetime64(EVAL_END)),
    }


FAST_PARAMS = {**M.PARAMS, "learning_rate": 0.1}
FAST_ROUNDS, FAST_EARLY = 600, 50


def run_xgb(name: str, X: pd.DataFrame, y: np.ndarray, m: dict, cols: list[str],
            y_fit: np.ndarray | None = None, weight: np.ndarray | None = None) -> np.ndarray:
    """Entrena XGBoost con la configuración rápida del 03b y devuelve los
    puntajes del período de evaluación. Guarda los puntajes en disco; si ya
    existen, los lee sin reentrenar."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f_scores, f_meta = CACHE / f"{name}.npy", CACHE / f"{name}.json"
    if f_scores.exists():
        return np.load(f_scores)
    t0 = time.time()
    yf = y[m["fit"]] if y_fit is None else y_fit
    w = None if weight is None else weight[m["fit"]]
    dtr = xgb.QuantileDMatrix(X.loc[m["fit"], cols], yf, weight=w, enable_categorical=True)
    des = xgb.QuantileDMatrix(X.loc[m["es"], cols], y[m["es"]], enable_categorical=True, ref=dtr)
    b = xgb.train(FAST_PARAMS, dtr, num_boost_round=FAST_ROUNDS, evals=[(des, "mayo")],
                  early_stopping_rounds=FAST_EARLY, verbose_eval=False)
    s = b.predict(xgb.DMatrix(X.loc[m["eval"], cols], enable_categorical=True),
                  iteration_range=(0, b.best_iteration + 1)).astype("float32")
    np.save(f_scores, s)
    meta = {"best_iteration": int(b.best_iteration), "minutos": round((time.time() - t0) / 60, 2),
            "variables": cols}
    f_meta.write_text(json.dumps(meta, ensure_ascii=False))
    print(f"{name}: {meta['minutos']} min, mejor iteración {meta['best_iteration']}")
    return s


def cached(name: str) -> np.ndarray | None:
    f = CACHE / f"{name}.npy"
    return np.load(f) if f.exists() else None


def save_scores(name: str, s: np.ndarray) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(CACHE / f"{name}.npy", np.asarray(s, dtype="float32"))
    return s


# ---------------- Métricas rápidas con pesos por día ----------------

class Evaluator:
    """Evalúa puntajes de un mismo período. Precalcula el orden de cada puntaje
    una sola vez; el bootstrap solo cambia los pesos de los días."""

    def __init__(self, y: np.ndarray, day: np.ndarray, typology: np.ndarray | None = None):
        self.y = np.asarray(y, dtype=np.int8)
        self.day_codes, self.days = pd.factorize(np.asarray(day), sort=True)
        self.D = len(self.days)
        self.typ = None if typology is None else np.asarray(typology)
        self._cache = OrderedDict()

    # --- AP con pesos de día (equivalente a average_precision_score si pesos = 1)
    def _prep(self, score):
        # La caché guarda también el arreglo: así su id() no puede reutilizarse
        # para otro puntaje mientras la entrada exista. Máximo 8 entradas.
        key = id(score)
        hit = self._cache.get(key)
        if hit is not None and hit[0] is score:
            self._cache.move_to_end(key)
            return hit[1], hit[2]
        s = np.asarray(score, dtype="float64")
        order = np.argsort(-s, kind="stable")
        ss = s[order]
        last = np.r_[ss[1:] != ss[:-1], True]   # última fila de cada grupo de empates
        self._cache[key] = (score, order, last)
        while len(self._cache) > 8:
            self._cache.popitem(last=False)
        return order, last

    def ap(self, score, day_w=None, y=None) -> float:
        order, last = self._prep(score)
        yy = (self.y if y is None else y)[order].astype("float64")
        w = np.ones(len(order)) if day_w is None else day_w[self.day_codes[order]]
        tp = np.cumsum(yy * w)[last]
        n = np.cumsum(w)[last]
        P = tp[-1]
        if P == 0:
            return float("nan")
        prec = np.divide(tp, n, out=np.zeros_like(tp), where=n > 0)
        rec = tp / P
        return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))

    # --- alertas por día: se selecciona una vez, luego todo es por día
    def daily_counts(self, score, k: int, seed: int = 0):
        from src.baseline import select_top_k
        sel = select_top_k(score, self.days[self.day_codes], k, seed)
        tp_d = np.bincount(self.day_codes, weights=(sel & (self.y == 1)), minlength=self.D)
        al_d = np.bincount(self.day_codes, weights=sel, minlength=self.D)
        pos_d = np.bincount(self.day_codes, weights=self.y, minlength=self.D)
        return tp_d, al_d, pos_d, sel

    @staticmethod
    def ops(tp_d, al_d, pos_d, day_w=None):
        w = np.ones_like(tp_d) if day_w is None else day_w
        tp, al, pos = (tp_d * w).sum(), (al_d * w).sum(), (pos_d * w).sum()
        rec = tp / pos if pos else float("nan")
        return {"recall": rec, "precisión": tp / al if al else float("nan"),
                "riesgo residual": 1 - rec}

    # --- bootstrap por bloques de días consecutivos
    def boot_weights(self, n_boot: int = 1000, block: int = 1, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        n_blocks = int(np.ceil(self.D / block))
        W = np.zeros((n_boot, self.D))
        for b in range(n_boot):
            starts = rng.integers(0, self.D - block + 1, n_blocks)
            idx = (starts[:, None] + np.arange(block)).ravel()[: self.D]
            W[b] = np.bincount(idx, minlength=self.D)
        return W

    def summary(self, scores: dict, k: int = 100, n_boot: int = 1000, block: int = 1,
                seed: int = 0) -> pd.DataFrame:
        """Tabla con estimación puntual e IC 95 % (percentiles) para AP y las
        métricas de k alertas por día."""
        W = self.boot_weights(n_boot, block, seed)
        prev = self.y.mean()
        rows = []
        for name, s in scores.items():
            tp_d, al_d, pos_d, _ = self.daily_counts(s, k)
            ap0 = self.ap(s)
            ap_b = np.array([self.ap(s, w) for w in W])
            op0 = self.ops(tp_d, al_d, pos_d)
            op_b = pd.DataFrame([self.ops(tp_d, al_d, pos_d, w) for w in W])
            r = {"modelo": name, "AP": ap0, "AP IC95": _ci(ap_b), "AP / prevalencia": ap0 / prev}
            for m_ in ("recall", "precisión", "riesgo residual"):
                r[f"{m_}@{k}"] = op0[m_]
                r[f"{m_}@{k} IC95"] = _ci(op_b[m_].to_numpy())
            rows.append(r)
        return pd.DataFrame(rows).set_index("modelo")

    def paired_diff(self, s_a, s_b, n_boot: int = 1000, block: int = 1, seed: int = 0) -> dict:
        """Diferencia de AP (a − b) con IC 95 % pareado (mismas réplicas)."""
        W = self.boot_weights(n_boot, block, seed)
        d = np.array([self.ap(s_a, w) - self.ap(s_b, w) for w in W])
        return {"diferencia AP": self.ap(s_a) - self.ap(s_b), "IC95": _ci(d)}

    def permutation_null(self, score, n_perm: int = 1000, seed: int = 0) -> np.ndarray:
        """AP de puntajes fijos con etiquetas de evaluación permutadas: la
        distribución del AP cuando no hay ninguna asociación."""
        rng = np.random.default_rng(seed)
        return np.array([self.ap(score, y=rng.permutation(self.y)) for _ in range(n_perm)])

    def by_segment(self, score, segment: np.ndarray, k: int = 100, n_boot: int = 1000) -> pd.DataFrame:
        """Métricas por segmento. Las k alertas diarias se eligen sobre el total
        del día; luego se mide qué fracción del lavado de cada segmento quedó dentro."""
        _, _, _, sel = self.daily_counts(score, k)
        W = self.boot_weights(n_boot)
        rows = []
        for g in pd.unique(segment):
            msk = segment == g
            y_g = self.y[msk]
            sub = Evaluator(y_g, self.days[self.day_codes[msk]])
            s_g = np.asarray(score)[msk]
            ap_g = sub.ap(s_g) if y_g.sum() else float("nan")
            # pesos por día del total, restringidos a los días presentes en el segmento
            W_g = W[:, pd.Index(self.days).get_indexer(sub.days)]
            ap_b = np.array([sub.ap(s_g, w) for w in W_g]) if y_g.sum() else np.array([np.nan])
            rows.append({"segmento": g, "transacciones": int(msk.sum()), "lavado": int(y_g.sum()),
                         "prevalencia": y_g.mean(), "AP": ap_g, "AP IC95": _ci(ap_b),
                         "AP / prevalencia": ap_g / y_g.mean() if y_g.sum() else np.nan,
                         f"% de su lavado en las {k} alertas/día":
                             (sel[msk] & (y_g == 1)).sum() / y_g.sum() if y_g.sum() else np.nan})
        return pd.DataFrame(rows).set_index("segmento").sort_index()

    def capacity_curve(self, score, ks=(10, 25, 50, 100, 200, 300, 500, 1000),
                       n_boot: int = 1000, block: int = 1) -> pd.DataFrame:
        W = self.boot_weights(n_boot, block)
        rows = []
        for k in ks:
            tp_d, al_d, pos_d, _ = self.daily_counts(score, k)
            o = self.ops(tp_d, al_d, pos_d)
            ob = pd.DataFrame([self.ops(tp_d, al_d, pos_d, w) for w in W])
            rows.append({"K (alertas/día)": k, "precisión": o["precisión"], "recall": o["recall"],
                         "riesgo residual": o["riesgo residual"],
                         "riesgo residual IC95": _ci(ob["riesgo residual"].to_numpy())})
        return pd.DataFrame(rows).set_index("K (alertas/día)")


def _ci(x) -> str:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return "—"
    lo, hi = np.percentile(x, [2.5, 97.5])
    return f"[{lo:.4f}, {hi:.4f}]"


def k_star(curve: pd.DataFrame, alpha: float) -> int | None:
    """Menor K de la curva con riesgo residual ≤ alpha (estimación empírica)."""
    ok = curve.index[curve["riesgo residual"] <= alpha]
    return int(ok.min()) if len(ok) else None
