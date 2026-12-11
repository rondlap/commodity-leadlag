"""Statistical core: the four lead-lag detection methods and their helpers.

Sign convention used everywhere: a POSITIVE lag k means the commodity return at
time t-k is compared with the sector return at time t, i.e. the commodity LEADS
by k periods. A negative lag means the sector leads.

The regressions are written directly in numpy so that (a) Granger tests can
include control variables and robust standard errors, which the stock
statsmodels helper cannot, and (b) thousands of rolling fits run quickly.
`leadlag/selftest.py` checks these implementations against statsmodels.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
from scipy import stats as sps


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def aggregate(df, freq: str):
    """Sum daily log returns (or daily changes) into weekly or monthly values."""
    if freq == "D":
        return df
    rule = {"W": "W-FRI", "M": "ME"}[freq]
    return df.resample(rule).sum(min_count=1)


def nw_lags(n: int) -> int:
    """Newey-West rule-of-thumb truncation lag."""
    return max(1, int(math.floor(4 * (n / 100.0) ** (2.0 / 9.0))))


def zero_fill_inside(s: pd.Series) -> pd.Series:
    """Replace gaps INSIDE a series' live range with 0 (used for masked roll days
    when the series is a regressor: a masked day carries no signal)."""
    s = s.astype(float).copy()
    fv, lv = s.first_valid_index(), s.last_valid_index()
    if fv is None:
        return s
    inside = (s.index >= fv) & (s.index <= lv)
    s[inside & s.isna().to_numpy()] = 0.0
    return s


def fdr_bh(pvals) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaNs are passed through)."""
    p = np.asarray(pvals, float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    order = np.argsort(p[ok])
    ranked = p[ok][order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def bonferroni(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    m = int((~np.isnan(p)).sum())
    return np.minimum(p * max(m, 1), 1.0)


# --------------------------------------------------------------------------
# OLS with optional heteroskedasticity/autocorrelation-robust covariance
# --------------------------------------------------------------------------
def ols(y, X, hac_lags=None):
    """Least squares. hac_lags=None -> classical covariance; 0 -> White (HC0);
    L>0 -> Newey-West with Bartlett weights and L lags."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    xtx_inv = np.linalg.pinv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    resid = y - X @ beta
    ssr = float(resid @ resid)
    dof = max(n - k, 1)
    if hac_lags is None:
        cov = ssr / dof * xtx_inv
    else:
        xe = X * resid[:, None]
        s = xe.T @ xe
        for lag in range(1, int(hac_lags) + 1):
            if lag >= n:
                break
            w = 1.0 - lag / (hac_lags + 1.0)
            g = xe[lag:].T @ xe[:-lag]
            s += w * (g + g.T)
        cov = xtx_inv @ s @ xtx_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    if hac_lags is None:
        p = 2 * sps.t.sf(np.abs(t), dof)
    else:
        p = 2 * sps.norm.sf(np.abs(t))
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ssr / tss if tss > 0 else np.nan
    return dict(beta=beta, se=se, t=t, p=p, cov=cov, resid=resid, ssr=ssr, n=n, k=k,
                r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / dof if tss > 0 else np.nan)


def wald(res, idx):
    """Joint test that the coefficients in `idx` are all zero (chi-square)."""
    idx = list(idx)
    b = res["beta"][idx]
    v = res["cov"][np.ix_(idx, idx)]
    try:
        stat = float(b @ np.linalg.solve(v, b))
    except np.linalg.LinAlgError:
        stat = float(b @ np.linalg.pinv(v) @ b)
    return stat, float(sps.chi2.sf(stat, len(idx)))


def design(y: pd.Series, x: pd.Series, x_lags, y_lags=(), controls: pd.DataFrame | None = None,
           contemporaneous=False):
    """Build the regression table: y_t on x_{t-k}, y_{t-j} and controls_{t-1}.

    Returns (frame, x_cols, other_cols). Rows with any missing value are dropped.
    Gaps inside x (masked roll days) are treated as zero signal so that one
    masked day does not delete every row that uses it as a lag.
    """
    xz = zero_fill_inside(x)
    yz = zero_fill_inside(y)
    cols = {"y": y.astype(float), "const": pd.Series(1.0, index=y.index)}
    x_cols = []
    if contemporaneous:
        cols["x_l0"] = x.astype(float)
        x_cols.append("x_l0")
    for k in x_lags:
        cols[f"x_l{k}"] = xz.shift(k)
        x_cols.append(f"x_l{k}")
    other = ["const"]
    for j in y_lags:
        cols[f"y_l{j}"] = yz.shift(j)
        other.append(f"y_l{j}")
    if controls is not None and len(controls.columns):
        for c in controls.columns:
            cols[f"{c}_l1"] = controls[c].astype(float).shift(1)
            other.append(f"{c}_l1")
    frame = pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan).dropna()
    return frame, x_cols, other


# --------------------------------------------------------------------------
# Method 1: cross-correlation function
# --------------------------------------------------------------------------
def cross_correlation(x: pd.Series, y: pd.Series, max_lag: int) -> pd.DataFrame:
    """corr(x_{t-k}, y_t) for k = -max_lag..max_lag, with p-values and a 95% band."""
    rows = []
    for k in range(-max_lag, max_lag + 1):
        pair = pd.concat([x.shift(k), y], axis=1).dropna()
        n = len(pair)
        if n < 10:
            rows.append((k, np.nan, n, np.nan, np.nan))
            continue
        a = pair.iloc[:, 0].to_numpy()
        b = pair.iloc[:, 1].to_numpy()
        sa, sb = a.std(), b.std()
        r = float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else np.nan
        if np.isnan(r) or abs(r) >= 1:
            p = np.nan
        else:
            tstat = r * math.sqrt((n - 2) / (1 - r * r))
            p = float(2 * sps.t.sf(abs(tstat), n - 2))
        rows.append((k, r, n, p, 1.96 / math.sqrt(n)))
    return pd.DataFrame(rows, columns=["lag", "corr", "n", "p", "band"])


def best_lag(ccf: pd.DataFrame, side="lead"):
    """Strongest lag on one side of zero. Returns (lag, corr, bonferroni_p)."""
    sub = ccf[ccf["lag"] > 0] if side == "lead" else ccf[ccf["lag"] < 0]
    sub = sub.dropna(subset=["corr"])
    if sub.empty:
        return np.nan, np.nan, np.nan
    row = sub.loc[sub["corr"].abs().idxmax()]
    return int(row["lag"]), float(row["corr"]), float(min(1.0, row["p"] * len(sub)))


# --------------------------------------------------------------------------
# Method 2: Granger causality (with optional controls and robust inference)
# --------------------------------------------------------------------------
def granger(y: pd.Series, x: pd.Series, max_lag=10, controls=None, fixed_lag=None):
    """Does x help predict y beyond y's own past (and the lagged controls)?

    Lag length p is chosen by BIC on a common sample unless fixed_lag is given.
    Returns the classical F-test and a Newey-West robust Wald test.
    """
    bic_rows = []
    if fixed_lag is None:
        full, _, _ = design(y, x, range(1, max_lag + 1), range(1, max_lag + 1), controls)
        if len(full) < 5 * max_lag + 20:
            return None
        yv = full["y"].to_numpy()
        ctrl_cols = [c for c in full.columns if c not in ("y",) and not c.startswith(("x_l", "y_l"))]
        for p in range(1, max_lag + 1):
            cols = ctrl_cols + [f"y_l{j}" for j in range(1, p + 1)] + [f"x_l{j}" for j in range(1, p + 1)]
            r = ols(yv, full[cols].to_numpy())
            n = r["n"]
            bic_rows.append((p, n * math.log(r["ssr"] / n) + len(cols) * math.log(n)))
        p_star = min(bic_rows, key=lambda t: t[1])[0]
    else:
        p_star = int(fixed_lag)
    frame, x_cols, other = design(y, x, range(1, p_star + 1), range(1, p_star + 1), controls)
    n = len(frame)
    if n < 5 * p_star + 20:
        return None
    yv = frame["y"].to_numpy()
    cols_u = other + x_cols
    xu = frame[cols_u].to_numpy()
    xr = frame[other].to_numpy()
    ru = ols(yv, xu)
    rr = ols(yv, xr)
    q = len(x_cols)
    dof = n - xu.shape[1]
    f_stat = ((rr["ssr"] - ru["ssr"]) / q) / (ru["ssr"] / dof) if ru["ssr"] > 0 else np.nan
    p_classic = float(sps.f.sf(f_stat, q, dof)) if np.isfinite(f_stat) else np.nan
    rh = ols(yv, xu, hac_lags=nw_lags(n))
    xi = [cols_u.index(c) for c in x_cols]
    w_stat, p_robust = wald(rh, xi)
    return dict(lag=p_star, n=n, f=float(f_stat), p=p_classic, wald=w_stat, p_robust=p_robust,
                coef=rh["beta"][xi], t=rh["t"][xi], sum_beta=float(rh["beta"][xi].sum()),
                r2_u=ru["r2"], r2_r=rr["r2"], bic=pd.DataFrame(bic_rows, columns=["lag", "bic"]))


# --------------------------------------------------------------------------
# Method 3: lagged (distributed-lag) regression and the baseline forecast
# --------------------------------------------------------------------------
def lagged_regression(y: pd.Series, x: pd.Series, lags=5, controls=None, own_lags=1):
    """y_t = a + sum_k b_k x_{t-k} + c y_{t-1} + d'controls_{t-1} + e_t, Newey-West errors."""
    frame, x_cols, other = design(y, x, range(1, lags + 1), range(1, own_lags + 1), controls)
    n = len(frame)
    if n < 5 * (lags + len(other)) + 20:
        return None
    yv = frame["y"].to_numpy()
    cols = other + x_cols
    res = ols(yv, frame[cols].to_numpy(), hac_lags=nw_lags(n))
    rr = ols(yv, frame[other].to_numpy())
    xi = [cols.index(c) for c in x_cols]
    w_stat, p_joint = wald(res, xi)
    table = pd.DataFrame(dict(term=cols, coef=res["beta"], se=res["se"], t=res["t"], p=res["p"]))
    xt = table[table["term"].isin(x_cols)].copy()
    xt["lag"] = [int(c.split("_l")[1]) for c in xt["term"]]
    top = xt.loc[xt["t"].abs().idxmax()]
    # standard error of the sum of the lag coefficients
    ones = np.zeros(len(cols))
    ones[xi] = 1.0
    sum_se = float(math.sqrt(max(ones @ res["cov"] @ ones, 0)))
    return dict(n=n, table=table, xtable=xt, r2=res["r2"], r2_restricted=rr["r2"],
                incr_r2=res["r2"] - rr["r2"], wald=w_stat, p_joint=p_joint,
                sum_beta=float(xt["coef"].sum()), sum_se=sum_se,
                top_lag=int(top["lag"]), top_t=float(top["t"]),
                start=frame.index[0], end=frame.index[-1])


def walk_forward(y: pd.Series, x: pd.Series, lags=5, controls=None, own_lags=1,
                 min_train=750, refit=21):
    """Expanding-window out-of-sample forecast.

    At each refit date the model is estimated only on data available up to
    then and used to predict the next `refit` periods. Three forecasts are
    compared: the historical mean, the control model (no commodity terms) and
    the full model (with commodity lags).
    """
    frame, x_cols, other = design(y, x, range(1, lags + 1), range(1, own_lags + 1), controls)
    n = len(frame)
    if n < min_train + 5 * refit:
        return None
    yv = frame["y"].to_numpy()
    xu = frame[other + x_cols].to_numpy()
    xr = frame[other].to_numpy()
    pu = np.full(n, np.nan)
    pr = np.full(n, np.nan)
    pm = np.full(n, np.nan)
    # normal equations accumulated block by block (same answer as refitting from scratch)
    au, cu = xu[:min_train].T @ xu[:min_train], xu[:min_train].T @ yv[:min_train]
    ar, cr = xr[:min_train].T @ xr[:min_train], xr[:min_train].T @ yv[:min_train]
    ysum = yv[:min_train].sum()
    for start in range(min_train, n, refit):
        stop = min(start + refit, n)
        bu = np.linalg.pinv(au) @ cu
        br = np.linalg.pinv(ar) @ cr
        pu[start:stop] = xu[start:stop] @ bu
        pr[start:stop] = xr[start:stop] @ br
        pm[start:stop] = ysum / start
        blk = slice(start, stop)
        au += xu[blk].T @ xu[blk]
        cu += xu[blk].T @ yv[blk]
        ar += xr[blk].T @ xr[blk]
        cr += xr[blk].T @ yv[blk]
        ysum += yv[blk].sum()
    m = ~np.isnan(pu)
    ya, fu, fr, fm = yv[m], pu[m], pr[m], pm[m]
    eu, er, em = (ya - fu) ** 2, (ya - fr) ** 2, (ya - fm) ** 2
    # Clark-West (2007) test for nested models: full vs control
    f = er - (eu - (fr - fu) ** 2)
    cw = float(f.mean() / (f.std(ddof=1) / math.sqrt(len(f)))) if f.std() > 0 else np.nan
    series = pd.DataFrame(dict(actual=ya, full=fu, control=fr, mean=fm,
                               cum_gain=np.cumsum(er - eu)), index=frame.index[m])
    return dict(n_oos=int(m.sum()),
                oos_r2_vs_mean=float(1 - eu.sum() / em.sum()),
                oos_r2_vs_control=float(1 - eu.sum() / er.sum()),
                control_r2_vs_mean=float(1 - er.sum() / em.sum()),
                cw=cw, cw_p=float(sps.norm.sf(cw)) if np.isfinite(cw) else np.nan,
                hit_full=float((np.sign(fu) == np.sign(ya)).mean()),
                hit_control=float((np.sign(fr) == np.sign(ya)).mean()),
                series=series)


# --------------------------------------------------------------------------
# Method 4: rolling correlation, and rolling stability of the lag relationship
# --------------------------------------------------------------------------
def rolling_correlation(x: pd.Series, y: pd.Series, window: int, lag: int = 0) -> pd.Series:
    return x.shift(lag).rolling(window, min_periods=int(0.8 * window)).corr(y)


def rolling_lag_stats(y, x, lags, window, step, controls=None) -> pd.DataFrame:
    """Re-estimate the lagged regression in rolling windows.
    Returns one row per window: sum of lag coefficients and joint p-value."""
    frame, x_cols, other = design(y, x, range(1, lags + 1), (1,), controls)
    n = len(frame)
    rows = []
    if n < window:
        return pd.DataFrame(columns=["end", "sum_beta", "p_joint", "n"])
    cols = other + x_cols
    xi = [cols.index(c) for c in x_cols]
    xa = frame[cols].to_numpy()
    yv = frame["y"].to_numpy()
    hl = nw_lags(window)
    for stop in range(window, n + 1, step):
        sl = slice(stop - window, stop)
        r = ols(yv[sl], xa[sl], hac_lags=hl)
        _, p = wald(r, xi)
        rows.append((frame.index[stop - 1], float(r["beta"][xi].sum()), p, window))
    return pd.DataFrame(rows, columns=["end", "sum_beta", "p_joint", "n"])


def subperiod_table(y, x, lags, periods, controls=None, corr_lag=1) -> pd.DataFrame:
    """Lagged relationship re-estimated inside fixed calendar blocks."""
    rows = []
    for label, a, b in periods:
        ys, xs = y.loc[a:b], x.loc[a:b]
        cs = controls.loc[a:b] if controls is not None else None
        if ys.notna().sum() < 5 * lags + 40 or xs.notna().sum() < 5 * lags + 40:
            continue
        lr = lagged_regression(ys, xs, lags, cs)
        pair0 = pd.concat([xs, ys], axis=1).dropna()
        pairk = pd.concat([xs.shift(corr_lag), ys], axis=1).dropna()
        if lr is None or len(pair0) < 30:
            continue
        rows.append(dict(period=label, n=lr["n"],
                         corr_lag0=float(np.corrcoef(pair0.iloc[:, 0], pair0.iloc[:, 1])[0, 1]),
                         corr_lead=float(np.corrcoef(pairk.iloc[:, 0], pairk.iloc[:, 1])[0, 1]),
                         sum_beta=lr["sum_beta"], sum_se=lr["sum_se"], p_joint=lr["p_joint"]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Stationarity (uses statsmodels: ADF and KPSS need tabulated critical values)
# --------------------------------------------------------------------------
def stationarity(s: pd.Series) -> dict:
    """ADF (null: unit root) and KPSS (null: stationary) for one series."""
    v = s.replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    out = dict(n=len(v), adf_stat=np.nan, adf_p=np.nan, kpss_stat=np.nan, kpss_p=np.nan)
    if len(v) < 50:
        return out
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except Exception:
        return out
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a = adfuller(v, autolag="AIC", maxlag=min(20, len(v) // 10))
        out["adf_stat"], out["adf_p"] = float(a[0]), float(a[1])
    except Exception:
        pass
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            k = kpss(v, regression="c", nlags="auto")
        out["kpss_stat"], out["kpss_p"] = float(k[0]), float(k[1])
    except Exception:
        pass
    return out


def stationarity_verdict(adf_p, kpss_p) -> str:
    if np.isnan(adf_p) or np.isnan(kpss_p):
        return "not tested"
    if adf_p < 0.05 and kpss_p >= 0.05:
        return "stationary"
    if adf_p >= 0.05 and kpss_p < 0.05:
        return "non-stationary"
    if adf_p < 0.05 and kpss_p < 0.05:
        return "mixed (no unit root, but level or variance shifts)"
    return "inconclusive"
