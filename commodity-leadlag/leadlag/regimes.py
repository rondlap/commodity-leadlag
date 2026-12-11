"""Market regimes: does the lead-lag relationship depend on market conditions?

Every regime label for day t uses only information available at the close of
day t-1, so a regime could have been known before the return it is paired with.
"""
import numpy as np
import pandas as pd

from .stats import design, nw_lags, ols, wald


def build_regimes(prices: pd.DataFrame, commodity: str) -> pd.DataFrame:
    idx = prices.index
    out = pd.DataFrame(index=idx)
    if "VIX" in prices:
        v = prices["VIX"].shift(1)
        out["Volatility (VIX)"] = np.where(v.isna(), None, np.where(v >= 20, "High VIX (20+)", "Low VIX (under 20)"))
    if "USREC" in prices:
        r = prices["USREC"].shift(1)
        out["Business cycle (NBER)"] = np.where(r.isna(), None, np.where(r >= 0.5, "Recession", "Expansion"))
    if commodity in prices:
        p = prices[commodity]
        ma = p.rolling(200, min_periods=150).mean()
        up = (p > ma).shift(1)
        out["Commodity trend (200-day)"] = np.where(ma.shift(1).isna(), None, np.where(up == True, "Commodity uptrend", "Commodity downtrend"))  # noqa: E712
    if "DXY" in prices:
        p = prices["DXY"]
        ma = p.rolling(200, min_periods=150).mean()
        up = (p > ma).shift(1)
        out["Dollar trend (200-day)"] = np.where(ma.shift(1).isna(), None, np.where(up == True, "Dollar uptrend", "Dollar downtrend"))  # noqa: E712
    if "UST10Y" in prices:
        ch = (prices["UST10Y"] - prices["UST10Y"].shift(63)).shift(1)
        out["Interest rates (3-month change)"] = np.where(ch.isna(), None, np.where(ch > 0, "Yields rising", "Yields falling"))
    era = np.where(idx < pd.Timestamp("2008-01-01"), "Before 2008",
                   np.where(idx < pd.Timestamp("2020-01-01"), "2008-2019", "2020 onward"))
    out["Era"] = era
    return out


def regime_table(y: pd.Series, x: pd.Series, labels: pd.Series, lags: int):
    """Lagged relationship inside each regime, plus a test that the regimes differ.

    Lags are built on the full calendar first and rows are then grouped by the
    regime of the day being predicted, so no lag ever skips across a gap.
    Returns (table, p_difference).
    """
    frame, x_cols, other = design(y, x, range(1, lags + 1), (1,), None, contemporaneous=True)
    lab = labels.reindex(frame.index)
    ok = lab.notna().to_numpy()
    frame, lab = frame[ok], lab[ok]
    lag_cols = [c for c in x_cols if c != "x_l0"]
    rows = []
    for name in pd.unique(lab):
        sub = frame[(lab == name).to_numpy()]
        if len(sub) < 5 * (lags + 3) + 30:
            continue
        cols = other + lag_cols
        res = ols(sub["y"].to_numpy(), sub[cols].to_numpy(), hac_lags=nw_lags(len(sub)))
        xi = [cols.index(c) for c in lag_cols]
        _, p = wald(res, xi)
        ones = np.zeros(len(cols))
        ones[xi] = 1
        rows.append(dict(regime=name, n=len(sub), share=len(sub) / len(frame),
                         corr_same_day=float(np.corrcoef(sub["x_l0"], sub["y"])[0, 1]),
                         corr_lag1=float(np.corrcoef(sub["x_l1"], sub["y"])[0, 1]),
                         sum_beta=float(res["beta"][xi].sum()),
                         sum_se=float(np.sqrt(max(ones @ res["cov"] @ ones, 0))), p_joint=p))
    table = pd.DataFrame(rows)
    p_diff = np.nan
    if len(table) >= 2:
        keep = lab.isin(table["regime"]).to_numpy()
        f2, l2 = frame[keep], lab[keep]
        base = table["regime"].iloc[0]
        parts = [f2[other + lag_cols].to_numpy()]
        n_inter = 0
        for name in table["regime"].iloc[1:]:
            d = (l2 == name).to_numpy().astype(float)[:, None]
            parts.append(d)
            parts.append(f2[lag_cols].to_numpy() * d)
            n_inter += 1
        xa = np.hstack(parts)
        res = ols(f2["y"].to_numpy(), xa, hac_lags=nw_lags(len(f2)))
        k0 = len(other) + len(lag_cols)
        idx = []
        for j in range(n_inter):
            startc = k0 + j * (1 + len(lag_cols)) + 1
            idx += list(range(startc, startc + len(lag_cols)))
        _, p_diff = wald(res, idx)
    return table, p_diff
