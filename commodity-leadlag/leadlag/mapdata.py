"""Link strengths for the relationship map.

Every link is measured on the same scale, the Geweke measure of linear
dependence (see docs/MODEL.md, section 3):

    same-period      F = -ln(1 - rho^2)                rho = same-period correlation
    commodity leads  F = ln(SSR_without / SSR_with)    commodity lags added to the sector's equation
    sector leads     F = the same with the roles swapped

Lead measures are reported ABOVE CHANCE: with q lags and n observations an
unrelated pair still produces F of about q/n, so q/n is subtracted (floored at
zero). That keeps a long noisy sample from looking like a web of weak leads.

Two sources:
    full_sample_links   the fitted lead-lag model (table model_summary), with controls
    rolling_links       a lighter version re-estimated in rolling windows, for the
                        animation through time (own lag + q commodity lags, no controls)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config as C
from . import stats as S

MEASURES = {
    "same": "Same-period co-movement",
    "lead": "Commodity leads sector",
    "follow": "Sector leads commodity",
}


def full_sample_links(ms: pd.DataFrame, freq: str, target: str, measure: str) -> pd.DataFrame:
    """One row per commodity-sector pair: source, target, strength and details."""
    d = ms[(ms["freq"] == freq) & (ms["target"] == target)].copy()
    if not len(d):
        return pd.DataFrame(columns=["source", "target", "strength", "commodity", "sector", "sig", "lag", "detail"])
    chance = d["var_order"] / d["n"]
    if measure == "same":
        st = d["f_inst"].clip(lower=0)
        src, tgt = d["commodity"], d["sector"]
        sig = (d["instant_p"] < 0.01).astype(int)
        lag = pd.Series(0, index=d.index)
        detail = "same-period correlation " + d["resid_corr"].map(lambda v: f"{v:+.2f}")
    elif measure == "lead":
        st = (d["f_xy"] - chance).clip(lower=0)
        src, tgt = d["commodity"], d["sector"]
        sig = (d["gx_q"] < 0.10).astype(int)
        lag = d["post_lag"]
        detail = "Granger q " + d["gx_q"].map(lambda v: f"{v:.3f}") + ", grade " + d["grade"].astype(str)
    else:
        st = (d["f_yx"] - chance).clip(lower=0)
        src, tgt = d["sector"], d["commodity"]
        sig = (d["gy_q"] < 0.10).astype(int)
        lag = d["post_rev_lag"]
        detail = "Granger q " + d["gy_q"].map(lambda v: f"{v:.3f}")
    return pd.DataFrame(dict(source=src.to_numpy(), target=tgt.to_numpy(), strength=st.to_numpy(), commodity=d["commodity"].to_numpy(),
                             sector=d["sector"].to_numpy(), sig=sig.to_numpy(), lag=lag.to_numpy(), detail=detail.to_numpy()))


def _lagmat(v: np.ndarray, lags: int) -> np.ndarray:
    n = len(v)
    out = np.zeros((n, lags))
    for k in range(1, lags + 1):
        out[k:, k - 1] = v[:-k]
    return out


def _ssr(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r)


def _window_measures(x: np.ndarray, y: np.ndarray, q: int) -> tuple[float, float, float, int]:
    """(same, x leads y, y leads x) Geweke measures above chance for one window."""
    n = len(x)
    xl, yl = _lagmat(x, q), _lagmat(y, q)
    sl = slice(q, n)
    xs, ys = x[sl], y[sl]
    m = len(xs)
    one = np.ones((m, 1))
    r = np.corrcoef(xs, ys)[0, 1]
    f_same = -math.log(max(1 - r * r, 1e-12)) if np.isfinite(r) else 0.0
    base_y = np.hstack([one, yl[sl, :1]])
    base_x = np.hstack([one, xl[sl, :1]])
    f_lead = math.log(_ssr(ys, base_y) / max(_ssr(ys, np.hstack([base_y, xl[sl]])), 1e-300))
    f_follow = math.log(_ssr(xs, base_x) / max(_ssr(xs, np.hstack([base_x, yl[sl]])), 1e-300))
    return f_same, max(f_lead - q / m, 0.0), max(f_follow - q / m, 0.0), m


def rolling_links(returns: pd.DataFrame, target: str = "raw", freq: str = "D", years: int = 3, q: int | None = None,
                  min_obs: int | None = None) -> pd.DataFrame:
    """Link strengths in rolling windows of `years` years, one window ending each calendar year.

    Returns a long table: window_end (year), commodity, sector and the three measures.
    """
    rd = S.aggregate(returns, freq)
    q = q or C.FREQ[freq]["reg_lags"]
    per_year = {"D": 252, "W": 52, "M": 12}[freq]
    min_obs = min_obs or int(0.6 * years * per_year)
    comms = [c for c in C.COMMODITIES if c in rd.columns]
    secs = [s for s in C.SECTORS if s in rd.columns]
    ys = sorted({d.year for d in rd.index})
    rows = []
    for end in ys:
        win = rd.loc[f"{end - years + 1}-01-01":f"{end}-12-31"]
        if len(win) < min_obs:
            continue
        for c in comms:
            xs = win[c]
            if xs.notna().sum() < min_obs:
                continue
            for s in secs:
                yv = win[s] - win["SPX"] if target == "excess" else win[s]
                pair = pd.concat([xs, yv], axis=1)
                fv = pair.dropna().index
                if len(fv) < min_obs:
                    continue
                pair = pair.loc[fv[0]:fv[-1]].fillna(0.0)  # masked roll days carry no signal
                f_same, f_lead, f_follow, m = _window_measures(pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy(), q)
                rows.append(dict(year=end, commodity=c, sector=s, same=f_same, lead=f_lead, follow=f_follow, n=m))
    return pd.DataFrame(rows)


def node_table(links: pd.DataFrame) -> pd.DataFrame:
    """Total strength of every node: what it sends, what it receives, and the sum."""
    out = links.groupby("source")["strength"].sum().rename("sent")
    inn = links.groupby("target")["strength"].sum().rename("received")
    t = pd.concat([out, inn], axis=1).fillna(0.0)
    t["total"] = t["sent"] + t["received"]
    return t
