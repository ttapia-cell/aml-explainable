"""Herramientas del cuaderno 03b (controles de validez).

- Cortes temporales del 03b: calentamiento, ajuste, parada temprana, evaluación.
- Corridas de XGBoost con caché en disco FIRMADA: cada resultado guarda una huella
  SHA-256 de todo lo que lo determina (dataset, variables, código, columnas,
  etiquetas, máscaras, hiperparámetros, regla de parada). Si la huella no
  coincide, se reentrena; nunca se reutiliza un resultado de otra configuración.
- Manifiesto de reproducibilidad en reports/03b_manifiesto.json.
- Métricas con bootstrap por bloques de días, calculadas sin reordenar los datos
  en cada réplica (AP ponderado sobre un orden fijo).
- Distribución nula por permutación de etiquetas de evaluación, global o dentro
  de cada día.
- Curva de capacidad exacta para todo K entero.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from src import model as M

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "processed" / "03b"
MODELS = ROOT / "models"
RUN_MANIFEST = ROOT / "reports" / "03b_manifiesto.json"

# ---------------- Cortes temporales del 03b ----------------
DATA_START = pd.Timestamp("2022-10-07")
FIT_END = pd.Timestamp("2023-05-01")    # ajuste: fin del período excluido a 30-abr
ES_END = pd.Timestamp("2023-06-01")     # parada temprana: mayo
EVAL_END = pd.Timestamp("2023-07-01")   # evaluación de los controles: junio (desarrollo)
# julio y agosto NO se usan en el 03b


def masks(ts: pd.Series, warmup_days: int = 30, fit_end=None, es_end=None,
          eval_end=None) -> dict:
    """warmup_days: días iniciales EXCLUIDOS del ajuste (sus filas no se usan para
    entrenar). Las variables de historial se calculan igual con todo el dataset.
    fit_end / es_end / eval_end: cortes superiores EXCLUSIVOS; por defecto, los del 03b."""
    t = ts.to_numpy()
    fe = np.datetime64(pd.Timestamp(fit_end or FIT_END))
    ee = np.datetime64(pd.Timestamp(es_end or ES_END))
    ve = np.datetime64(pd.Timestamp(eval_end or EVAL_END))
    fit_start = np.datetime64(DATA_START + pd.Timedelta(days=warmup_days))
    return {
        "fit": (t >= fit_start) & (t < fe),
        "es": (t >= fe) & (t < ee),
        "eval": (t >= ee) & (t < ve),
    }


FAST_PARAMS = {**M.PARAMS, "learning_rate": 0.1}
FAST_ROUNDS, FAST_EARLY = 600, 50


# ---------------- Huellas para la caché ----------------

def _h(*parts) -> str:
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            a = np.ascontiguousarray(p)
            if a.dtype == bool:
                a = np.packbits(a)
            h.update(str(a.dtype).encode() + str(a.shape).encode())
            h.update(a.tobytes())
        elif p is None:
            h.update(b"<None>")
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"|")
    return h.hexdigest()


def code_sha256() -> dict:
    """Huella de los módulos que determinan el entrenamiento."""
    return {f: hashlib.sha256((ROOT / "src" / f).read_bytes()).hexdigest()[:16]
            for f in ("data.py", "features.py", "model.py", "validation.py")}


def columns_sha256(X: pd.DataFrame, cols: list[str]) -> list:
    """Huella de los valores, el tipo y el orden de las columnas que usa un modelo.
    Cubre variables creadas en un cuaderno, que no pasan por features.py."""
    out = []
    for c in cols:
        s = X[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            v = np.ascontiguousarray(s.cat.codes.to_numpy())
            extra = list(map(str, s.cat.categories))
        else:
            v = np.ascontiguousarray(s.to_numpy())
            extra = None
        h = hashlib.sha256(str(s.dtype).encode() + v.tobytes() + json.dumps(extra).encode()).hexdigest()[:16]
        out.append([c, str(s.dtype), h])
    return out


class Context:
    """Lo común a todas las corridas de una ejecución: datos, huella del dataset y
    de las variables, y el manifiesto que se va llenando."""

    def __init__(self, X: pd.DataFrame, y: np.ndarray, m: dict, data_fingerprint: dict,
                 manifest_path: Path | None = None):
        self.X, self.y, self.m = X, np.asarray(y), m
        self.manifest_path = RUN_MANIFEST if manifest_path is None else Path(manifest_path)
        self.data_fp = {**data_fingerprint, "codigo": code_sha256(),
                        "xgboost": xgb.__version__, "filas": len(X)}
        self.manifest = {"datos": self.data_fp, "python": platform.python_version(),
                         "corridas": {}}

    def save_manifest(self):
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(json.dumps(self.manifest, indent=1, ensure_ascii=False))


def run_xgb(ctx: Context, name: str, cols: list[str], *, m: dict | None = None,
            y_fit: np.ndarray | None = None, y_es: np.ndarray | None = None,
            params: dict | None = None, rounds: int = FAST_ROUNDS,
            early: int | None = FAST_EARLY, fixed_rounds: int | None = None,
            save_model: bool = False, tag: str = "03b") -> np.ndarray:
    """Entrena XGBoost y devuelve los puntajes del período de evaluación.

    y_fit / y_es: etiquetas alternativas de ajuste / parada temprana (controles
    negativos). fixed_rounds: entrena exactamente ese número de árboles, sin
    parada temprana. La caché se usa solo si la huella coincide.
    tag: prefijo de modelos y subcarpeta de caché. "03b" conserva las rutas
    originales; cualquier otro valor (p. ej. "07") usa rutas propias y no puede
    sobrescribir los resultados de junio."""
    m = ctx.m if m is None else m
    X, y = ctx.X, ctx.y
    p = {**FAST_PARAMS, **(params or {})}
    yf = y[m["fit"]] if y_fit is None else np.asarray(y_fit)
    ye = y[m["es"]] if y_es is None else np.asarray(y_es)
    fp = _h(ctx.data_fp, columns_sha256(X, list(cols)), p, rounds, early, fixed_rounds,
            m["fit"], m["es"], m["eval"], yf.astype("int8"), ye.astype("int8"))

    cdir = CACHE if tag == "03b" else CACHE.parent / tag
    cdir.mkdir(parents=True, exist_ok=True)
    f_scores, f_meta = cdir / f"{name}.npy", cdir / f"{name}.json"
    f_model = MODELS / f"{tag}_{name}.json"
    if f_scores.exists() and f_meta.exists():
        meta = json.loads(f_meta.read_text())
        if meta.get("huella") == fp and (not save_model or f_model.exists()):
            ctx.manifest["corridas"][name] = meta
            return np.load(f_scores)
        print(f"{name}: la caché no corresponde a esta configuración; se reentrena.")

    t0 = time.time()
    dtr = xgb.QuantileDMatrix(X.loc[m["fit"], cols], yf, enable_categorical=True)
    if fixed_rounds is not None:
        b = xgb.train(p, dtr, num_boost_round=fixed_rounds, verbose_eval=False)
        n_used = fixed_rounds
    else:
        des = xgb.QuantileDMatrix(X.loc[m["es"], cols], ye, enable_categorical=True, ref=dtr)
        hist = {}
        b = xgb.train(p, dtr, num_boost_round=rounds, evals=[(des, "mayo")],
                      early_stopping_rounds=early, verbose_eval=False, evals_result=hist)
        n_used = b.best_iteration + 1
        curve = next(iter(hist["mayo"].values()))
        trayectoria = {str(i + 1): round(float(curve[i]), 5) for i in range(0, len(curve), 50)}
    dev = xgb.DMatrix(X.loc[m["eval"], cols], enable_categorical=True)
    s = b.predict(dev, iteration_range=(0, n_used)).astype("float32")
    n_trained = b.num_boosted_rounds()
    meta = {"huella": fp, "arboles_usados": int(n_used), "arboles_entrenados": int(n_trained),
            "tope_de_arboles": fixed_rounds or rounds,
            "llego_al_tope": bool(n_trained >= (fixed_rounds or rounds)),
            "minutos": round((time.time() - t0) / 60, 2), "variables": list(cols),
            "parametros": {k: p[k] for k in ("max_depth", "learning_rate") if k in p}
                          | ({"interaction_constraints": p["interaction_constraints"]}
                             if "interaction_constraints" in p else {})}
    if fixed_rounds is None:
        meta["metrica_mayo_cada_50_arboles" if tag == "03b"
             else "metrica_parada_cada_50_arboles"] = trayectoria
    if save_model:
        MODELS.mkdir(exist_ok=True)
        bt = b[:n_used]                       # solo los árboles que se usan al predecir
        path = f_model
        bt.save_model(path)
        chk = xgb.Booster(model_file=str(path)).predict(dev).astype("float32")
        meta["modelo"] = str(path.relative_to(ROOT))
        meta["modelo_reproduce_puntajes"] = bool(np.allclose(chk, s, atol=1e-6))
        if not meta["modelo_reproduce_puntajes"]:
            raise RuntimeError("El modelo guardado no reproduce los puntajes.")
    np.save(f_scores, s)
    f_meta.write_text(json.dumps(meta, ensure_ascii=False))
    ctx.manifest["corridas"][name] = meta
    tope = " (entrenó hasta el tope: puede estar subestimado)" if meta["llego_al_tope"] and fixed_rounds is None else ""
    print(f"{name}: {meta['minutos']} min, {n_used} árboles usados de {n_trained} entrenados{tope}")
    return s


def matrix_score64(levels: pd.DataFrame, weights, factors) -> np.ndarray:
    """Puntaje de la matriz en float64, redondeado a 10 decimales para que dos
    combinaciones teóricamente empatadas queden empatadas de verdad."""
    return np.round(levels[factors].to_numpy(dtype="float64") @ np.asarray(weights, dtype="float64"), 10)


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
        self._day_idx = [np.flatnonzero(self.day_codes == d) for d in range(self.D)]

    # --- AP con pesos de día (equivalente a average_precision_score si pesos = 1)
    def _prep(self, score):
        # La caché guarda también el arreglo: así su id() no puede reutilizarse para
        # otro puntaje mientras la entrada exista. Además compara una huella de los
        # valores, por si el arreglo se modificó en el lugar. Máximo 8 entradas.
        key = id(score)
        a = np.asarray(score)
        fp = hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()
        hit = self._cache.get(key)
        if hit is not None and hit[0] is score and hit[1] == fp:
            self._cache.move_to_end(key)
            return hit[2], hit[3]
        s = a.astype("float64")
        order = np.argsort(-s, kind="stable")
        ss = s[order]
        last = np.r_[ss[1:] != ss[:-1], True]   # última fila de cada grupo de empates
        self._cache[key] = (score, fp, order, last)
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

    def ap_boot(self, score, W: np.ndarray) -> np.ndarray:
        """AP para muchas réplicas de pesos de día a la vez (una por fila de W).
        Solo importan los grupos de empate que contienen ilícitas: en ellos se
        calculan, por día, las ilícitas y las filas acumuladas, y el AP de cada
        réplica es una combinación lineal de esas cuentas."""
        order, last = self._prep(score)
        yy = self.y[order]
        dc = self.day_codes[order]
        gid = np.r_[0, np.cumsum(last[:-1])]
        g_end = np.flatnonzero(last)
        gp = np.unique(gid[yy == 1])
        e = g_end[gp]
        Cn = np.empty((len(e), self.D))
        Cp = np.empty((len(e), self.D))
        for d in range(self.D):
            rows_d = np.flatnonzero(dc == d)
            pos_d = rows_d[yy[rows_d] == 1]
            Cn[:, d] = np.searchsorted(rows_d, e, side="right")
            Cp[:, d] = np.searchsorted(pos_d, e, side="right")
        TP = Cp @ W.T
        N = Cn @ W.T
        dTP = np.diff(np.vstack([np.zeros((1, W.shape[0])), TP]), axis=0)
        prec = np.divide(TP, N, out=np.zeros_like(TP), where=N > 0)
        P = TP[-1]
        return np.where(P > 0, (dTP * prec).sum(0) / np.where(P > 0, P, 1), np.nan)

    # --- rango diario (proceso en lote al cierre del día; empates al azar con semilla)
    def daily_rank(self, score, seed: int = 0) -> np.ndarray:
        n = len(score)
        noise = np.random.default_rng(seed).random(n)
        order = np.lexsort((noise, -np.asarray(score, dtype="float64"), self.day_codes))
        d_sorted = self.day_codes[order]
        starts = np.r_[0, np.flatnonzero(np.diff(d_sorted)) + 1]
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n) - np.repeat(starts, np.diff(np.r_[starts, n]))
        return rank                                  # 0 = primera alerta del día

    def daily_counts(self, score, k: int, seed: int = 0, rank=None):
        r = self.daily_rank(score, seed) if rank is None else rank
        sel = r < k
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
                seed: int = 0, level: float = 0.95, W: np.ndarray | None = None) -> pd.DataFrame:
        """Estimación puntual e IC (percentiles, nivel `level`) para AP y métricas con k
        alertas/día. W: réplicas ya generadas (para compartirlas entre análisis)."""
        W = self.boot_weights(n_boot, block, seed) if W is None else W
        L = f"IC{round(level * 100):d}"
        prev = self.y.mean()
        rows = []
        for name, s in scores.items():
            tp_d, al_d, pos_d, _ = self.daily_counts(s, k)
            ap0 = self.ap(s)
            ap_b = self.ap_boot(s, W)
            op0 = self.ops(tp_d, al_d, pos_d)
            op_b = pd.DataFrame([self.ops(tp_d, al_d, pos_d, w) for w in W])
            r = {"modelo": name, "AP": ap0, f"AP {L}": _ci(ap_b, level), "AP / prevalencia": ap0 / prev}
            for m_ in ("recall", "precisión", "riesgo residual"):
                r[f"{m_}@{k}"] = op0[m_]
                r[f"{m_}@{k} {L}"] = _ci(op_b[m_].to_numpy(), level)
            rows.append(r)
        return pd.DataFrame(rows).set_index("modelo")

    def paired_diff(self, s_a, s_b, k: int = 100, n_boot: int = 1000, block: int = 1,
                    seed: int = 0, W: np.ndarray | None = None) -> dict:
        """Diferencias a − b de AP y de recall@k con IC 95 % pareado (mismas réplicas).
        La diferencia de riesgo residual es la de recall con signo cambiado."""
        W = self.boot_weights(n_boot, block, seed) if W is None else W
        d_ap = self.ap_boot(s_a, W) - self.ap_boot(s_b, W)
        ca, cb = self.daily_counts(s_a, k), self.daily_counts(s_b, k)
        d_rec = np.array([self.ops(*ca[:3], w)["recall"] - self.ops(*cb[:3], w)["recall"] for w in W])
        return {"Δ AP": self.ap(s_a) - self.ap(s_b), "Δ AP IC95": _ci(d_ap),
                f"Δ recall@{k}": self.ops(*ca[:3])["recall"] - self.ops(*cb[:3])["recall"],
                f"Δ recall@{k} IC95": _ci(d_rec),
                "IC de Δ AP excluye 0": bool(np.percentile(d_ap, 2.5) > 0 or np.percentile(d_ap, 97.5) < 0)}

    def contrast(self, terms: list, W: np.ndarray, level: float = 0.99) -> dict:
        """Contraste lineal de AP, sum(c_i * AP(s_i)), con IC pareado (mismas réplicas W).
        terms: lista de (puntaje, coeficiente). Devuelve valores SIN redondear;
        las decisiones del protocolo se toman con "inf"."""
        est = sum(c * self.ap(s) for s, c in terms)
        boot = sum(c * self.ap_boot(s, W) for s, c in terms)
        lo, hi = ci_bounds(boot, level)
        return {"estimación": float(est), "inf": lo, "sup": hi, "nivel": level,
                "réplicas": int(np.isfinite(boot).sum())}

    def permutation_null(self, score, n_perm: int = 1000, seed: int = 0,
                         by_day: bool = False) -> np.ndarray:
        """AP de puntajes fijos con etiquetas de evaluación permutadas.
        by_day=False: permutación global (intercambiabilidad total).
        by_day=True: se permuta dentro de cada día (conserva cuántas ilícitas hay cada día).
        Solo se sortean las posiciones de las ilícitas en el orden del puntaje: el AP
        depende únicamente de en qué grupos de empate caen."""
        order, last = self._prep(score)
        n = len(order)
        gid = np.r_[0, np.cumsum(last[:-1])]
        n_at_end = (np.flatnonzero(last) + 1).astype("float64")   # filas acumuladas al cierre de cada grupo
        P = int(self.y.sum())
        rng = np.random.default_rng(seed)
        if by_day:
            pos_in_order = np.empty(n, dtype=np.int64)
            pos_in_order[order] = np.arange(n)
            day_pos = [pos_in_order[ix] for ix in self._day_idx]
            k_d = [int(self.y[ix].sum()) for ix in self._day_idx]
        out = np.empty(n_perm)
        for i in range(n_perm):
            if by_day:
                p = np.concatenate([dp[rng.choice(len(dp), k, replace=False)] for dp, k in zip(day_pos, k_d) if k])
            else:
                p = rng.choice(n, P, replace=False)
            g, cnt = np.unique(gid[p], return_counts=True)
            tp = np.cumsum(cnt)
            out[i] = float(np.sum(cnt / P * tp / n_at_end[g]))
        return out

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
            W_g = W[:, pd.Index(self.days).get_indexer(sub.days)]
            ap_b = sub.ap_boot(s_g, W_g) if y_g.sum() else np.array([np.nan])
            rows.append({"segmento": g, "transacciones": int(msk.sum()),
                         "transacciones ilícitas": int(y_g.sum()),
                         "prevalencia": y_g.mean(), "AP": ap_g, "AP IC95": _ci(ap_b),
                         "AP / prevalencia": ap_g / y_g.mean() if y_g.sum() else np.nan,
                         f"% de sus ilícitas en las {k} alertas/día":
                             (sel[msk] & (y_g == 1)).sum() / y_g.sum() if y_g.sum() else np.nan})
        return pd.DataFrame(rows).set_index("segmento").sort_index()

    # --- capacidad: curva exacta para todo K entero
    def capacity_exact(self, score, k_max: int = 2000, n_boot: int = 1000, block: int = 1,
                       alphas=(0.5, 0.2, 0.1, 0.05), seed: int = 0):
        """Devuelve (curva, kstar):
        curva: riesgo residual para K = 1..k_max con IC 95 % puntual (no simultáneo).
        kstar: K*(α) = menor K entero con riesgo residual ≤ α, con IC 95 % bootstrap."""
        r = self.daily_rank(score, seed)
        pos = self.y == 1
        # C[d, K-1] = ilícitas del día d con rango < K
        C = np.zeros((self.D, k_max), dtype=np.float64)
        rp, dp = r[pos], self.day_codes[pos]
        keep = rp < k_max
        np.add.at(C, (dp[keep], rp[keep]), 1)
        C = np.cumsum(C, axis=1)
        pos_d = np.bincount(self.day_codes, weights=pos, minlength=self.D)
        risk0 = 1 - C.sum(0) / pos_d.sum()
        W = self.boot_weights(n_boot, block, seed)
        risk_b = np.empty((n_boot, k_max), dtype=np.float32)
        for i in range(0, n_boot, 100):
            w = W[i:i + 100]
            risk_b[i:i + 100] = 1 - (w @ C) / (w @ pos_d)[:, None]
        curve = pd.DataFrame({"K": np.arange(1, k_max + 1), "riesgo residual": risk0,
                              "IC95 inf": np.percentile(risk_b, 2.5, axis=0),
                              "IC95 sup": np.percentile(risk_b, 97.5, axis=0)}).set_index("K")

        def first_k(risk, a):
            ok = risk <= a
            return int(np.argmax(ok) + 1) if ok.any() else None

        rows = []
        for a in alphas:
            k0 = first_k(risk0, a)
            kb = np.array([first_k(rb, a) or np.nan for rb in risk_b], dtype=float)
            frac = np.mean(~np.isnan(kb))
            rows.append({"α": a, "K*": k0 if k0 else f"> {k_max}",
                         "K* IC95": (f"[{np.nanpercentile(kb, 2.5):.0f}, {np.nanpercentile(kb, 97.5):.0f}]"
                                     if frac == 1 else f"en {frac:.0%} de las réplicas se alcanza con K ≤ {k_max}")})
        return curve, pd.DataFrame(rows).set_index("α")


def ci_bounds(x, level: float = 0.95) -> tuple[float, float]:
    """Percentiles bilaterales del nivel pedido (0,99 → 0,5 y 99,5), sin redondear."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    a = (1 - level) / 2 * 100
    lo, hi = np.percentile(x, [a, 100 - a])
    return float(lo), float(hi)


def _ci(x, level: float = 0.95) -> str:
    lo, hi = ci_bounds(x, level)
    return "—" if np.isnan(lo) else f"[{lo:.4f}, {hi:.4f}]"
