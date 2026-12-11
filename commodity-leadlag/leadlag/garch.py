"""GARCH(1,1) and GARCH(1,1)-X volatility models, estimated by Gaussian quasi-maximum likelihood.

    e_t = sqrt(h_t) * z_t,            z_t ~ (0, 1)
    h_t = omega + alpha * e_{t-1}^2 + beta * h_{t-1} + gamma * v_{t-1}

`v` is an optional non-negative external series (in the lead-lag model: the
other market's squared shock), so gamma > 0 means that the other market's
turbulence yesterday raises this market's variance today: a VOLATILITY lead.

The series is scaled to unit variance before optimisation and v to unit mean,
so alpha, beta and gamma are scale-free; omega and h are returned in the
original units. Standard errors are Bollerslev-Wooldridge (robust to
non-normal z_t), from numerical derivatives.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats as sps
from scipy.optimize import minimize
from scipy.signal import lfilter

_STARTS = [(0.05, 0.90), (0.10, 0.80), (0.02, 0.97), (0.15, 0.60)]


def _variance_path(theta, e2, v, h0):
    omega, alpha, beta = theta[0], theta[1], theta[2]
    s = omega + alpha * e2[:-1]
    if v is not None:
        s = s + theta[3] * v[:-1]
    h = np.empty(len(e2))
    h[0] = h0
    if len(e2) > 1:
        h[1:] = lfilter([1.0], [1.0, -beta], s, zi=[beta * h0])[0]
    return np.maximum(h, 1e-10)


def _loglik_obs(theta, e2, v, h0):
    h = _variance_path(theta, e2, v, h0)
    return -0.5 * (math.log(2 * math.pi) + np.log(h) + e2 / h)


def _robust_cov(theta, e2, v, h0):
    """Sandwich covariance A^-1 B A^-1 from numerical scores and Hessian."""
    k = len(theta)
    n = len(e2)
    step = np.maximum(np.abs(theta), 1e-2) * 1e-4

    def scores(th):
        g = np.empty((n, k))
        for i in range(k):
            up, dn = th.copy(), th.copy()
            up[i] += step[i]
            dn[i] -= step[i]
            g[:, i] = (_loglik_obs(up, e2, v, h0) - _loglik_obs(dn, e2, v, h0)) / (2 * step[i])
        return g

    g0 = scores(theta)
    hess = np.empty((k, k))
    for i in range(k):
        up, dn = theta.copy(), theta.copy()
        up[i] += step[i]
        dn[i] -= step[i]
        hess[:, i] = (scores(up).sum(0) - scores(dn).sum(0)) / (2 * step[i])
    a = -(hess + hess.T) / 2
    b = g0.T @ g0
    try:
        ai = np.linalg.inv(a)
    except np.linalg.LinAlgError:
        ai = np.linalg.pinv(a)
    return ai @ b @ ai


def fit_garch(e, exog=None, start=None, robust_se=True) -> dict | None:
    """Fit GARCH(1,1), or GARCH(1,1)-X when `exog` (non-negative, same length) is given.

    Returns None when there are too few observations or the optimiser fails.
    """
    e = np.asarray(e, float)
    n = len(e)
    if n < 200 or not np.isfinite(e).all():
        return None
    sd = float(e.std())
    if sd <= 0:
        return None
    es = (e - e.mean()) / sd
    e2 = es * es
    v = None
    v_scale = 1.0
    if exog is not None:
        v = np.asarray(exog, float)
        v_scale = float(v.mean())
        if v_scale <= 0 or not np.isfinite(v).all():
            return None
        v = v / v_scale
    h0 = 1.0
    k = 3 if v is None else 4

    def nll(th):
        if th[1] + th[2] >= 0.99999:
            return 1e10
        return -float(_loglik_obs(th, e2, v, h0).sum())

    bounds = [(1e-7, 5.0), (0.0, 0.9999), (0.0, 0.9999)] + ([(0.0, 5.0)] if v is not None else [])
    cons = [dict(type="ineq", fun=lambda th: 0.9999 - th[1] - th[2])]
    starts = []
    if start is not None:
        starts.append(np.asarray(start, float))
    for a0, b0 in _STARTS:
        th = [max(1 - a0 - b0, 1e-4), a0, b0]
        if v is not None:
            th.append(0.01)
            th[0] = max(th[0] - 0.01, 1e-4)
        starts.append(np.asarray(th, float))
    best = None
    for th0 in starts:
        th0 = np.clip(th0[:k] if len(th0) >= k else np.append(th0, 0.0), [b[0] for b in bounds], [b[1] for b in bounds])
        try:
            r = minimize(nll, th0, method="SLSQP", bounds=bounds, constraints=cons,
                         options=dict(maxiter=300, ftol=1e-10))
        except Exception:
            continue
        if np.isfinite(r.fun) and (best is None or r.fun < best.fun - 1e-9):
            best = r
    if best is None or best.fun >= 1e9:
        return None
    th = np.asarray(best.x, float)
    h = _variance_path(th, e2, v, h0)
    ll_scaled = -float(best.fun)
    se = np.full(k, np.nan)
    if robust_se:
        try:
            cov = _robust_cov(th, e2, v, h0)
            se = np.sqrt(np.clip(np.diag(cov), 0, None))
        except Exception:
            pass
    pers = float(th[1] + th[2])
    out = dict(n=n, omega=float(th[0] * sd * sd), alpha=float(th[1]), beta=float(th[2]),
               gamma=float(th[3]) if v is not None else np.nan,
               se_alpha=float(se[1]), se_beta=float(se[2]), se_gamma=float(se[3]) if v is not None else np.nan,
               persistence=pers,
               half_life=float(math.log(0.5) / math.log(pers)) if 0 < pers < 1 else np.inf,
               loglik=ll_scaled - n * math.log(sd), h=h * sd * sd, z=(e - e.mean()) / np.sqrt(h * sd * sd),
               theta=th, converged=bool(best.success), uncond_var=sd * sd)
    return out


def garch_x_test(e, other_e, base: dict | None = None) -> dict | None:
    """Volatility lead test: does the other market's squared shock at t-1 raise
    this market's variance at t?  H0: gamma = 0 against gamma > 0.

    gamma sits on the boundary of the parameter space under H0, so the
    likelihood-ratio statistic follows a 50:50 mixture of chi2(0) and chi2(1).
    """
    e = np.asarray(e, float)
    o = np.asarray(other_e, float)
    if base is None:
        base = fit_garch(e, robust_se=False)
    if base is None:
        return None
    start = np.append(base["theta"], 0.0)
    full = fit_garch(e, exog=o * o, start=start, robust_se=True)
    if full is None:
        return None
    lr = max(2 * (full["loglik"] - base["loglik"]), 0.0)
    p_lr = 0.5 * float(sps.chi2.sf(lr, 1)) if lr > 0 else 1.0
    # With fat-tailed shocks the LR statistic over-rejects, so the headline p-value is the
    # one-sided robust (Bollerslev-Wooldridge) z-test; the LR version is kept for reference.
    se = full["se_gamma"]
    p = float(sps.norm.sf(full["gamma"] / se)) if np.isfinite(se) and se > 0 and full["gamma"] > 1e-8 else (1.0 if full["gamma"] <= 1e-8 else p_lr)
    return dict(gamma=full["gamma"], se_gamma=full["se_gamma"], lr=float(lr), p=p, p_lr=p_lr,
                alpha=full["alpha"], beta=full["beta"], loglik=full["loglik"], loglik_base=base["loglik"])
