"""Time-varying lead: a state-space model estimated with the Kalman filter.

    observation   y_t    = beta_t * s_t + e_t,        e_t ~ N(0, sigma^2 * h_t)
    state         beta_t = beta_{t-1} + eta_t,        eta_t ~ N(0, sigma^2 * q)

y_t is the follower's return after its own lags and the controls have been
partialled out, and s_t is the leader's lagged signal (same partialling). In
the lead-lag model s_t is the fitted full-sample lead term, so beta_t is a
MULTIPLIER: 1 = the lead is at its full-sample average strength, 0 = switched
off, negative = reversed. h_t is an optional known variance path (from the
GARCH model) so turbulent days get less weight.

q is the only free parameter (sigma^2 is concentrated out of the likelihood).
q = 0 gives a constant coefficient, i.e. ordinary (weighted) least squares, so
the likelihood-ratio test of q = 0 is a formal test of "the lead never
changed". q = 0 is on the boundary, so the statistic is a 50:50 mixture of
chi2(0) and chi2(1).

`block` > 1 holds beta fixed inside blocks of that many observations (state
noise accumulates between blocks). This is an exact filter for that model and
makes long daily samples fast.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps
from scipy.optimize import minimize_scalar

_P0 = 1e8  # diffuse prior variance for the first state (in units of sigma^2)


def _blocks(y, s, h, block):
    n = len(y)
    w = 1.0 / h
    edges = np.arange(0, n, block)
    a = np.add.reduceat(s * s * w, edges)
    c = np.add.reduceat(s * y * w, edges)
    d = np.add.reduceat(y * y * w, edges)
    cnt = np.diff(np.append(edges, n)).astype(float)
    last = np.append(edges[1:], n) - 1
    return a, c, d, cnt, last


def _filter(a, c, d, cnt, q, keep=False):
    """Information-form Kalman filter over blocks. Returns the concentrated
    log-likelihood (up to a constant that does not depend on q)."""
    m = len(a)
    b, p = 0.0, _P0
    quad = 0.0
    logdet = 0.0
    if keep:
        bf, pf, pp = np.empty(m), np.empty(m), np.empty(m)
    al, cl, dl, nl = a.tolist(), c.tolist(), d.tolist(), cnt.tolist()
    for j in range(m):
        aj, cj = al[j], cl[j]
        f = 1.0 + aj * p
        innov = cj - aj * b
        quad += dl[j] - 2.0 * b * cj + b * b * aj - p * innov * innov / f
        logdet += math.log(f)
        p = p / f
        b = b + p * innov
        if keep:
            bf[j], pf[j] = b, p
        p = p + q * nl[j]
        if keep:
            pp[j] = p
    n = float(sum(nl))
    sigma2 = max(quad / n, 1e-300)
    ll = -0.5 * (n * math.log(sigma2) + logdet)
    if keep:
        return ll, sigma2, bf, pf, pp
    return ll, sigma2


def tvp_lead(y, s, h=None, index=None, block: int = 1, level: float = 0.90) -> dict | None:
    """Estimate the time-varying multiplier beta_t. Returns None if the signal is degenerate."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    n = len(y)
    if n < 60 or s.std() <= 0:
        return None
    h = np.ones(n) if h is None else np.asarray(h, float) / float(np.mean(h))
    scale = float(s.std())
    ss = s / scale                       # unit-variance signal, so q is comparable across pairs
    a, c, d, cnt, last = _blocks(y, ss, h, max(int(block), 1))
    ll0, _ = _filter(a, c, d, cnt, 0.0)
    grid = np.arange(-9.0, 0.01, 1.0)
    vals = [_filter(a, c, d, cnt, 10.0 ** g)[0] for g in grid]
    g0 = float(grid[int(np.argmax(vals))])
    opt = minimize_scalar(lambda g: -_filter(a, c, d, cnt, 10.0 ** g)[0], bounds=(g0 - 1.0, min(g0 + 1.0, 1.0)),
                          method="bounded", options=dict(xatol=0.05))
    q_hat, ll1 = 10.0 ** float(opt.x), -float(opt.fun)
    if ll1 <= ll0 + 1e-8:
        q_hat, ll1 = 0.0, ll0
    lr = max(2 * (ll1 - ll0), 0.0)
    p_tv = 0.5 * float(sps.chi2.sf(lr, 1)) if lr > 0 else 1.0
    ll, sigma2, bf, pf, pp = _filter(a, c, d, cnt, q_hat, keep=True)
    m = len(a)
    bs, ps = bf.copy(), pf.copy()
    for j in range(m - 2, -1, -1):       # Rauch-Tung-Striebel smoother
        gain = pf[j] / pp[j] if pp[j] > 0 else 0.0
        bs[j] = bf[j] + gain * (bs[j + 1] - bf[j])
        ps[j] = pf[j] + gain * gain * (ps[j + 1] - pp[j])
    zc = float(sps.norm.ppf(0.5 + level / 2))
    # back to the scale of the original signal
    beta_s, se_s = bs / scale, np.sqrt(np.clip(ps * sigma2, 0, None)) / scale
    beta_f, se_f = bf / scale, np.sqrt(np.clip(pf * sigma2, 0, None)) / scale
    idx = pd.Index(np.arange(n))[last] if index is None else pd.Index(index)[last]
    path = pd.DataFrame(dict(beta=beta_s, se=se_s, lo=beta_s - zc * se_s, hi=beta_s + zc * se_s,
                             beta_filtered=beta_f, se_filtered=se_f), index=idx)
    weight = cnt / cnt.sum()
    active = (path["lo"] > 0).to_numpy()
    reversed_ = (path["hi"] < 0).to_numpy()
    return dict(q=q_hat * scale ** -2, q_std=q_hat, lr=float(lr), p_time_varying=p_tv, sigma2=float(sigma2),
                loglik=ll1, loglik_const=ll0, path=path, level=level,
                share_active=float(weight[active].sum()), share_reversed=float(weight[reversed_].sum()),
                beta_now=float(beta_f[-1]), se_now=float(se_f[-1]),
                beta_min=float(beta_s.min()), beta_max=float(beta_s.max()), n_blocks=m, block=int(block))
