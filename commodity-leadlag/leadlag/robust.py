"""Model-free cross-checks of the lead-lag model.

The model in `leadlag/model.py` is linear and parametric. These two checks
make no such assumptions, so agreement between them and the model is evidence
that a detected lead is not an artefact of the model's form.

1. Surrogate cross-correlation test. The largest cross-correlation on each
   side of lag zero is compared with what random-sign surrogates of x produce.
   Flipping the sign of x_t at random keeps the size of every move (so
   volatility clustering shared with y is preserved) but destroys any linear
   relation between x and y at every lag. Taking the maximum over lags inside
   each surrogate corrects for having searched many lags.

2. Frequency-domain coherence and phase (Welch). Coherence says how strongly
   the two series are related at slow versus fast frequencies; the phase says
   which one is ahead at that frequency, converted here to time units.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import signal as sig

from . import stats as S


def prewhiten(s: pd.Series, max_p: int = 5) -> pd.Series:
    """Residuals of an AR(p) fit (p by BIC), so that a series' own
    autocorrelation cannot masquerade as cross-correlation (Haugh, 1976)."""
    v = S.zero_fill_inside(s)
    cols = {"y": s.astype(float)}
    for j in range(1, max_p + 1):
        cols[f"l{j}"] = v.shift(j)
    f = pd.DataFrame(cols).dropna()
    if len(f) < 10 * max_p + 30:
        return s - s.mean()
    yv = f["y"].to_numpy()
    n = len(yv)
    best = (n * math.log(float(((yv - yv.mean()) ** 2).sum()) / n) + math.log(n), None)
    for p in range(1, max_p + 1):
        X = np.column_stack([np.ones(n)] + [f[f"l{j}"].to_numpy() for j in range(1, p + 1)])
        r = S.ols(yv, X)
        bic = n * math.log(r["ssr"] / n) + (p + 1) * math.log(n)
        if bic < best[0]:
            best = (bic, r["resid"])
    out = pd.Series(np.nan, index=s.index)
    out.loc[f.index] = yv - yv.mean() if best[1] is None else best[1]
    return out


def _std(v: np.ndarray) -> np.ndarray:
    ok = ~np.isnan(v)
    out = np.zeros(len(v))
    sd = v[ok].std()
    if sd > 0:
        out[ok] = (v[ok] - v[ok].mean()) / sd
    return out


def surrogate_ccf_test(x: pd.Series, y: pd.Series, max_lag: int = 10, n_surr: int = 500,
                       whiten: bool = True, seed: int = 0) -> dict | None:
    """Family-wise p-values for 'x leads y' and 'y leads x' from random-sign surrogates."""
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).astype(float)
    if whiten:
        df["x"], df["y"] = prewhiten(df["x"]), prewhiten(df["y"])
    fv = df.dropna().index
    if len(fv) < 5 * max_lag + 30:
        return None
    df = df.loc[fv[0]:fv[-1]]
    xs, ys = _std(df["x"].to_numpy()), _std(df["y"].to_numpy())
    n = len(xs)
    lags = np.arange(-max_lag, max_lag + 1)

    def ccf(xm):                      # xm: (B, n) -> (B, 2L+1); lag k pairs x[t-k] with y[t]
        out = np.empty((xm.shape[0], len(lags)))
        for i, k in enumerate(lags):
            if k >= 0:
                out[:, i] = xm[:, : n - k] @ ys[k:] / (n - k)
            else:
                out[:, i] = xm[:, -k:] @ ys[: n + k] / (n + k)
        return out

    obs = ccf(xs[None, :])[0]
    rng = np.random.default_rng(seed)
    lead, follow = lags > 0, lags < 0
    t_lead, t_follow = np.abs(obs[lead]).max(), np.abs(obs[follow]).max()
    asym = float((obs[lead] ** 2).sum() - (obs[follow] ** 2).sum())
    null_lead, null_follow, null_asym, null_abs = [], [], [], []
    for start in range(0, n_surr, 100):
        b = min(100, n_surr - start)
        signs = rng.integers(0, 2, size=(b, n)) * 2.0 - 1.0
        c = ccf(signs * xs[None, :])
        null_lead.append(np.abs(c[:, lead]).max(1))
        null_follow.append(np.abs(c[:, follow]).max(1))
        null_asym.append((c[:, lead] ** 2).sum(1) - (c[:, follow] ** 2).sum(1))
        null_abs.append(np.abs(c))
    nl, nf, na = np.concatenate(null_lead), np.concatenate(null_follow), np.concatenate(null_asym)
    band = np.percentile(np.concatenate(null_abs), 95, axis=0)
    kl = int(lags[lead][np.abs(obs[lead]).argmax()])
    kf = int(lags[follow][np.abs(obs[follow]).argmax()])
    return dict(table=pd.DataFrame(dict(lag=lags, corr=obs, band=band)), n=n, whitened=whiten, n_surr=n_surr,
                lead_lag=kl, lead_corr=float(obs[lags == kl][0]), p_lead=float((1 + (nl >= t_lead).sum()) / (1 + n_surr)),
                follow_lag=kf, follow_corr=float(obs[lags == kf][0]), p_follow=float((1 + (nf >= t_follow).sum()) / (1 + n_surr)),
                asymmetry=asym, p_asymmetry=float((1 + (np.abs(na) >= abs(asym)).sum()) / (1 + n_surr)),
                band_max=float(np.percentile(nl, 95)))


def coherence_phase(x: pd.Series, y: pd.Series, bands=((2, 5), (5, 20), (20, 60), (60, 250))) -> dict | None:
    """Coherence and phase lead by frequency band.

    `bands` are (shortest, longest) cycle lengths in periods. A positive
    `lead` means x is ahead of y at that frequency, by that many periods.
    """
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).astype(float)
    fv = df.dropna().index
    if len(fv) < 200:
        return None
    df = df.loc[fv[0]:fv[-1]]
    xv = S.zero_fill_inside(df["x"]).to_numpy()
    yv = S.zero_fill_inside(df["y"]).to_numpy()
    n = len(xv)
    nper = int(min(512, 2 ** int(math.log2(max(n // 6, 32)))))
    f, pxy = sig.csd(xv, yv, nperseg=nper, detrend="constant")
    _, pxx = sig.welch(xv, nperseg=nper, detrend="constant")
    _, pyy = sig.welch(yv, nperseg=nper, detrend="constant")
    k_seg = max(n // nper, 2)
    coh = np.abs(pxy) ** 2 / (pxx * pyy)
    rows = []
    for lo, hi in bands:
        m = (f > 1.0 / hi) & (f <= 1.0 / lo)
        if m.sum() < 1 or hi > nper:
            continue
        cxy = pxy[m].sum()
        c2 = float(abs(cxy) ** 2 / (pxx[m].sum() * pyy[m].sum()))
        fbar = float((f[m] * np.abs(pxy[m])).sum() / np.abs(pxy[m]).sum())
        phase = float(np.angle(cxy))
        dof = k_seg * int(m.sum())
        thr = 1 - 0.05 ** (1.0 / max(dof - 1, 1))
        # scipy's csd is conj(X) * Y, so y_t = x_{t-d} gives phase = -2*pi*f*d
        rows.append(dict(band=f"{lo}-{hi}", cycle_lo=lo, cycle_hi=hi, coherence=c2, threshold=float(thr),
                         significant=bool(c2 > thr), phase=phase, lead=-phase / (2 * math.pi * fbar),
                         in_phase=bool(abs(phase) < math.pi / 2)))
    return dict(bands=pd.DataFrame(rows), freq=f, coherence=coh, phase=np.angle(pxy), nperseg=nper, n=n)
