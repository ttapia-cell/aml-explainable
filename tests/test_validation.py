"""Pruebas de src/validation.py: métricas contra sklearn y caché firmada."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from src import validation as V


@pytest.fixture
def small():
    rng = np.random.default_rng(0)
    n = 20000
    y = (rng.random(n) < 0.02).astype(int)
    day = np.repeat(pd.date_range("2023-06-01", periods=20), n // 20)
    s = np.round(rng.random(n) + 0.4 * y * rng.random(n), 2)   # con empates
    return y, day, s


def test_ap_igual_a_sklearn_y_bootstrap_igual_a_bucle(small):
    y, day, s = small
    E = V.Evaluator(y, day)
    assert abs(E.ap(s) - average_precision_score(y, s)) < 1e-12
    W = E.boot_weights(50, block=3)
    W[:, :4] = 0
    loop = np.array([E.ap(s, w) for w in W])
    assert np.allclose(E.ap_boot(s, W), loop, atol=1e-12)


def test_cache_de_orden_no_confunde_arreglos(small):
    y, day, s = small
    E = V.Evaluator(y, day)
    rng = np.random.default_rng(1)
    for _ in range(50):                       # arreglos temporales: id() se reutiliza
        t = np.round(rng.random(len(y)) + 0.3 * y, 2)
        assert abs(E.ap(t) - average_precision_score(y, t)) < 1e-12
    a = s.copy()
    E.ap(a)
    a[:] = a[::-1]                            # modificado en el lugar
    assert abs(E.ap(a) - average_precision_score(y, a)) < 1e-12


def test_curva_de_capacidad_exacta(small):
    y, day, s = small
    E = V.Evaluator(y, day)
    curve, _ = E.capacity_exact(s, k_max=300, n_boot=20)
    r = E.daily_rank(s)
    for K in (1, 17, 300):
        exp = 1 - ((r < K) & (y == 1)).sum() / y.sum()
        assert abs(curve.loc[K, "riesgo residual"] - exp) < 1e-12


def test_cache_firmada_reentrena_si_cambia_la_configuracion(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "CACHE", tmp_path)
    monkeypatch.setattr(V, "RUN_MANIFEST", tmp_path / "man.json")
    rng = np.random.default_rng(0)
    n = 3000
    X = pd.DataFrame({"a": rng.random(n), "b": rng.random(n)})
    y = ((X["a"] + 0.3 * rng.random(n)) > 1.0).astype(int).to_numpy()
    m = {"fit": np.arange(n) < 2000, "es": (np.arange(n) >= 2000) & (np.arange(n) < 2500),
         "eval": np.arange(n) >= 2500}
    ctx = V.Context(X, y, m, {"fuente_sha256": "x"})
    s1 = V.run_xgb(ctx, "t", ["a", "b"], rounds=20, early=5)
    meta1 = (tmp_path / "t.json").read_text()
    s2 = V.run_xgb(ctx, "t", ["a", "b"], rounds=20, early=5)          # misma huella: caché
    assert np.array_equal(s1, s2) and (tmp_path / "t.json").read_text() == meta1
    V.run_xgb(ctx, "t", ["a"], rounds=20, early=5)                    # otras columnas: reentrena
    assert (tmp_path / "t.json").read_text() != meta1
    yp = rng.permutation(y[m["fit"]])
    V.run_xgb(ctx, "t", ["a"], rounds=20, early=5, y_fit=yp)          # otras etiquetas: reentrena
    V.run_xgb(ctx, "t", ["a", "b"], rounds=20, early=5, y_fit=yp)
    meta3 = (tmp_path / "t.json").read_text()
    V.run_xgb(ctx, "t", ["a", "b"], rounds=20, early=5, y_fit=yp,
              params={"interaction_constraints": [["a"], ["b"]]})     # otros parámetros: reentrena
    assert (tmp_path / "t.json").read_text() != meta3
    meta4 = (tmp_path / "t.json").read_text()
    X["b"] = X["b"] * 2                                                 # mismos nombres, otros valores: reentrena
    V.run_xgb(ctx, "t", ["a", "b"], rounds=20, early=5, y_fit=yp,
              params={"interaction_constraints": [["a"], ["b"]]})
    assert (tmp_path / "t.json").read_text() != meta4
    import json as _j
    m5 = _j.loads((tmp_path / "t.json").read_text())
    assert m5["arboles_entrenados"] >= m5["arboles_usados"]
    assert m5["llego_al_tope"] == (m5["arboles_entrenados"] >= 20)


def test_nulo_rapido_igual_al_calculo_completo(small):
    y, day, s = small
    E = V.Evaluator(y, day)
    order, last = E._prep(s)
    gid = np.r_[0, np.cumsum(last[:-1])]
    ne = (np.flatnonzero(last) + 1).astype(float)
    rng = np.random.default_rng(5)
    P = int(y.sum())
    for _ in range(20):
        pos = rng.choice(len(y), P, replace=False)
        yp = np.zeros(len(y), dtype=np.int8)
        yp[order[pos]] = 1
        g, c = np.unique(gid[pos], return_counts=True)
        fast = np.sum(c / P * np.cumsum(c) / ne[g])
        assert abs(fast - E.ap(s, y=yp)) < 1e-12
    nd = E.permutation_null(s, n_perm=30, by_day=True)
    assert np.all((nd > 0) & (nd < 1))


def test_nulo_rapido_misma_distribucion_que_el_original(small):
    """El método original permutaba todas las etiquetas y recalculaba el AP completo.
    El rápido sortea solo las posiciones de las ilícitas. Ambos generan un subconjunto
    uniforme de posiciones de tamaño P (global) o de tamaño k_d dentro de cada día (por
    día), así que la distribución del AP es la misma. Se compara con Kolmogorov-Smirnov."""
    from scipy.stats import ks_2samp
    y, day, s = small
    E = V.Evaluator(y, day)
    rng = np.random.default_rng(9)
    orig_global = np.array([E.ap(s, y=rng.permutation(E.y)) for _ in range(400)])
    orig_dia = []
    for _ in range(400):
        yp = np.zeros_like(E.y)
        for ix in E._day_idx:
            k = int(E.y[ix].sum())
            yp[ix[rng.choice(len(ix), k, replace=False)]] = 1
        orig_dia.append(E.ap(s, y=yp))
    assert ks_2samp(orig_global, E.permutation_null(s, 400, seed=1)).pvalue > 0.01
    assert ks_2samp(np.array(orig_dia), E.permutation_null(s, 400, seed=2, by_day=True)).pvalue > 0.01


def test_ci_level_and_contrast():
    from src.validation import ci_bounds
    x = np.arange(10001, dtype=float)
    assert np.allclose(ci_bounds(x, 0.99), (50.0, 9950.0))
    assert np.allclose(ci_bounds(x, 0.95), (250.0, 9750.0))
    rng = np.random.default_rng(1)
    n, D = 6000, 30
    day = np.repeat(np.arange(D), n // D)
    y = (rng.random(n) < 0.05).astype(int)
    s1 = y + rng.normal(0, 0.8, n); s2 = y + rng.normal(0, 1.5, n)
    ev = V.Evaluator(y, day)
    W = ev.boot_weights(500, block=3, seed=0)
    c = ev.contrast([(s1, 1.0), (s2, -1.0)], W, 0.99)
    assert abs(c["estimación"] - (ev.ap(s1) - ev.ap(s2))) < 1e-12
    d = ev.ap_boot(s1, W) - ev.ap_boot(s2, W)
    assert np.isclose(c["inf"], np.percentile(d, 0.5))
    c2 = ev.contrast([(s1, 1.0), (s2, -0.9)], W, 0.99)
    assert c2["estimación"] > c["estimación"]


def test_masks_custom_cuts():
    from src.validation import masks
    ts = pd.Series(pd.date_range("2022-10-07", "2023-08-23 23:00", freq="6h"))
    m = masks(ts, 30, "2023-06-01", "2023-07-01", "2023-08-24")
    assert ts[m["eval"]].min() == pd.Timestamp("2023-07-01")
    assert ts[m["eval"]].max() == pd.Timestamp("2023-08-23 18:00")
    assert ts[m["es"]].dt.month.unique().tolist() == [6]
    assert not (m["fit"] & m["es"]).any() and not (m["es"] & m["eval"]).any()
