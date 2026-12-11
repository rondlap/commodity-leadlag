"""Validation on data with a known answer.

Recipe: take a REAL commodity return series x and a REAL sector return series,
then break any true link between them by rotating the sector series in time
by a random offset of several years (it keeps its own volatility clustering
and fat tails). Add strength * x_{t-L}: the only relationship left is the one
planted, with a known lag L. With strength = 0 nothing is planted, so any
"detection" is a false positive.

Each of the four methods is then asked two questions: is there a lead-lag
relationship (at the 5% level), and at which lag?
"""
import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from .stats import nw_lags, ols, wald

METHODS = ["Cross-correlation", "Granger causality", "Lagged regression", "Rolling correlation"]


def make_synthetic(x: np.ndarray, y_base: np.ndarray, lag: int, strength: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """strength is in correlation-like units: the planted term has standard
    deviation strength * sd(y_base)."""
    n = len(x)
    off = int(rng.integers(n // 4, 3 * n // 4))
    y = np.roll(y_base, off).astype(float)
    if strength != 0 and lag > 0:
        xl = np.empty(n)
        xl[:lag] = 0.0
        xl[lag:] = x[:-lag]
        y = y + strength * np.std(y_base) / np.std(x) * xl
    return x.astype(float), y


def _lagmat(x: np.ndarray, max_lag: int) -> np.ndarray:
    n = len(x)
    return np.column_stack([x[max_lag - k: n - k] for k in range(1, max_lag + 1)])


def detect_all(x: np.ndarray, y: np.ndarray, max_lag=10, window=252, alpha=0.05) -> dict:
    """Run the four detectors. Returns method -> (significant, detected_lag)."""
    n = len(x)
    xl = _lagmat(x, max_lag)            # columns: x_{t-1}..x_{t-L}
    yl = _lagmat(y, max_lag)
    yt = y[max_lag:]
    m = len(yt)
    out = {}
    # 1. cross-correlation at lags 1..L, Bonferroni across the L lags
    xc = xl - xl.mean(0)
    yc = yt - yt.mean()
    r = (xc * yc[:, None]).sum(0) / np.sqrt((xc ** 2).sum(0) * (yc ** 2).sum())
    t = r * np.sqrt((m - 2) / (1 - r ** 2))
    p = 2 * sps.t.sf(np.abs(t), m - 2)
    k = int(np.argmax(np.abs(r)))
    out[METHODS[0]] = (bool(p[k] * max_lag < alpha), k + 1)
    # 2. Granger: BIC lag choice, robust Wald on the x lags
    const = np.ones((m, 1))
    best = None
    for q in range(1, max_lag + 1):
        xa = np.hstack([const, yl[:, :q], xl[:, :q]])
        res = ols(yt, xa)
        bic = m * math.log(res["ssr"] / m) + xa.shape[1] * math.log(m)
        if best is None or bic < best[0]:
            best = (bic, q)
    q = best[1]
    xa = np.hstack([const, yl[:, :q], xl[:, :q]])
    res = ols(yt, xa, hac_lags=nw_lags(m))
    idx = list(range(1 + q, 1 + 2 * q))
    _, pg = wald(res, idx)
    out[METHODS[1]] = (bool(pg < alpha), int(np.argmax(np.abs(res["t"][idx]))) + 1)
    # 3. distributed-lag regression with all L lags, joint robust Wald
    xa = np.hstack([const, yl[:, :1], xl])
    res = ols(yt, xa, hac_lags=nw_lags(m))
    idx = list(range(2, 2 + max_lag))
    _, pl = wald(res, idx)
    out[METHODS[2]] = (bool(pl < alpha), int(np.argmax(np.abs(res["t"][idx]))) + 1)
    # 4. rolling correlation: lag-k correlation in non-overlapping windows,
    #    t-test that the average window correlation is non-zero (Bonferroni)
    nw = m // window
    if nw >= 4:
        xs = xl[: nw * window].reshape(nw, window, max_lag)
        ys = yt[: nw * window].reshape(nw, window)
        xs = xs - xs.mean(1, keepdims=True)
        ys = ys - ys.mean(1, keepdims=True)
        rw = (xs * ys[:, :, None]).sum(1) / np.sqrt((xs ** 2).sum(1) * (ys ** 2).sum(1)[:, None])
        tm = rw.mean(0) / (rw.std(0, ddof=1) / math.sqrt(nw))
        pr = 2 * sps.t.sf(np.abs(tm), nw - 1)
        k = int(np.argmax(np.abs(tm)))
        out[METHODS[3]] = (bool(pr[k] * max_lag < alpha), k + 1)
    else:
        out[METHODS[3]] = (False, 0)
    return out


def monte_carlo(x: np.ndarray, y_base: np.ndarray, lags=(1, 3, 5), strengths=(0.0, 0.02, 0.04, 0.07, 0.10),
                n_sims=100, max_lag=10, window=252, seed=11, progress=None) -> pd.DataFrame:
    """Detection rate and lag accuracy for every method over a grid of planted lags and strengths."""
    rng = np.random.default_rng(seed)
    ok = ~(np.isnan(x) | np.isnan(y_base))
    x, y_base = x[ok], y_base[ok]
    rows = []
    cells = [(L, s) for L in lags for s in strengths]
    for ci, (L, s) in enumerate(cells):
        hits = {m: 0 for m in METHODS}
        right = {m: 0 for m in METHODS}
        both = {m: 0 for m in METHODS}
        for _ in range(n_sims):
            xs, ys = make_synthetic(x, y_base, L, s, rng)
            d = detect_all(xs, ys, max_lag, window)
            for m in METHODS:
                sig, lag = d[m]
                hits[m] += sig
                right[m] += (lag == L)
                both[m] += (sig and lag == L)
        for m in METHODS:
            rows.append(dict(true_lag=L, strength=s, method=m, n_sims=n_sims,
                             detect_rate=hits[m] / n_sims, lag_accuracy=right[m] / n_sims,
                             correct_rate=both[m] / n_sims))
        if progress:
            progress((ci + 1) / len(cells))
    return pd.DataFrame(rows)
