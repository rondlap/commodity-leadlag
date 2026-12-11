"""Self-test: checks the statistical code against statsmodels and known answers.

    python -m leadlag.selftest
"""
import sys

import numpy as np
import pandas as pd

from . import config as C
from . import stats as S
from .data import roll_days
from .synthetic import detect_all, make_synthetic

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def model_checks(rng, have_sm):
    """The lead-lag model (model.py, garch.py, kalman.py, robust.py, network.py)."""
    import warnings

    from . import garch as GA
    from . import kalman as K
    from . import model as M
    from . import robust as R
    from .network import lead_lag_network
    warnings.simplefilter("ignore")
    n = 3000
    x = rng.standard_normal(n)
    e = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(2, n):
        y[t] = 0.4 * x[t] + 0.15 * x[t - 2] + 0.1 * y[t - 1] + e[t]
    xs, ys = pd.Series(x, name="X"), pd.Series(y, name="Y")
    res = M.fit(xs, ys, spec=M.ModelSpec(max_lag=6, n_boot=200))
    bx = res.coef[res.coef.equation == "x"]["coef"].to_numpy()
    by = res.coef[res.coef.equation == "y"]["coef"].to_numpy()
    if have_sm:
        from statsmodels.tsa.api import VAR
        v = VAR(pd.DataFrame(dict(x=x, y=y))).fit(res.p, trend="c")
        A = M._var_matrices(bx, by, res.p)
        check("Model: VAR coefficients match statsmodels", np.allclose(A, v.coefs, atol=1e-8))
        check("Model: moving-average (impulse-response) matrices match statsmodels",
              np.allclose(M.ma_matrices(A, 8), v.ma_rep(8), atol=1e-8))
        check("Model: residual covariance matches statsmodels", np.allclose(res.sigma, v.resid.cov().to_numpy() * (v.nobs - 1) / v.nobs, rtol=1e-6))
    check("Model: selects VAR order 2 for a lag-2 process", res.p == 2, f"order {res.p}")
    check("Model: Granger test finds x -> y and not y -> x",
          res.granger["xy"]["p_robust"] < 0.001 and res.granger["yx"]["p_robust"] > 0.01,
          f"p {res.granger['xy']['p_robust']:.1e} / {res.granger['yx']['p_robust']:.2f}")
    q = res.irf["xy"]
    check("Model: same-period impulse response recovers the true 0.40", abs(q["instant"] - 0.4) < 0.05, f"{q['instant']:.3f}")
    check("Model: delayed (pure lead) response peaks at lag 2 and its band excludes zero",
          q["peak_lag"] == 2 and q["delayed_pure_lo"] > 0, f"lag {q['peak_lag']}, [{q['delayed_pure_lo']:.3f}, {q['delayed_pure_hi']:.3f}]")
    po = res.posterior
    check("Model: lag posterior puts the lead at lag 2 and rejects the reverse",
          po["xy"]["mode"] == 2 and po["xy"]["p_lead"] > 0.99 and po["yx"]["p_lead"] < 0.5,
          f"P(lead) {po['xy']['p_lead']:.3f}, reverse {po['yx']['p_lead']:.3f}")
    ge = res.geweke
    check("Model: Geweke shares sum to one and same-period dominates", abs(ge["share_xy"] + ge["share_yx"] + ge["share_inst"] - 1) < 1e-9
          and ge["share_inst"] > ge["share_xy"] > ge["share_yx"])
    check("Model: verdict is 'X leads Y'", res.verdict["direction_code"] == "x_leads" and res.verdict["grade"] in ("Strong", "Moderate"),
          res.verdict["grade"])
    check("Model: Kalman filter with no state noise reproduces least squares (multiplier 1)",
          res.tvp is not None and (res.tvp["q_std"] > 0 or abs(res.tvp["beta_now"] - 1) < 1e-3), f"{res.tvp['beta_now']:.4f}")
    check("Model: report renders", len(res.summary()) > 3000 and isinstance(res.row(), dict))
    # no relationship -> no detection
    r0 = M.fit(pd.Series(rng.standard_normal(n)), pd.Series(rng.standard_normal(n)), spec=M.ModelSpec(max_lag=6, n_boot=200))
    check("Model: unrelated series give 'Not detected' and a low lead probability",
          r0.verdict["grade"] == "Not detected" and r0.posterior["xy"]["p_lead"] < 0.5, f"P(lead) {r0.posterior['xy']['p_lead']:.3f}")
    # GARCH recovers known parameters
    m = 6000
    h, ee, z = np.ones(m), np.zeros(m), rng.standard_normal(m)
    for t in range(m):
        if t:
            h[t] = 0.05 + 0.08 * ee[t - 1] ** 2 + 0.87 * h[t - 1]
        ee[t] = np.sqrt(h[t]) * z[t]
    g = GA.fit_garch(ee)
    check("GARCH: recovers alpha = 0.08 and beta = 0.87 within 3 standard errors",
          abs(g["alpha"] - 0.08) < 3 * g["se_alpha"] and abs(g["beta"] - 0.87) < 3 * g["se_beta"], f"alpha {g['alpha']:.3f}, beta {g['beta']:.3f}")
    # volatility lead: x's squared shock drives y's variance
    xv = rng.standard_normal(m)
    hv = 0.5 + 0.5 * np.r_[1.0, xv[:-1] ** 2]
    yv = np.sqrt(hv) * rng.standard_normal(m)
    vt, vt0 = GA.garch_x_test(yv, xv), GA.garch_x_test(xv, yv)
    check("GARCH-X: detects a planted volatility lead and not its reverse", vt["p"] < 0.001 and vt0["p"] > 0.01, f"p {vt['p']:.1e} / {vt0['p']:.2f}")
    # time-varying lead: switches on half way
    s = rng.standard_normal(4000)
    b = np.where(np.arange(4000) < 2000, 0.0, 0.3)
    tv = K.tvp_lead(b * s + rng.standard_normal(4000), s, block=5)
    pth = tv["path"]["beta"].to_numpy()
    check("Kalman: detects a lead that switches on, and tracks it", tv["p_time_varying"] < 0.001 and pth[:200].mean() < 0.1 and pth[-200:].mean() > 0.2,
          f"early {pth[:200].mean():.2f}, late {pth[-200:].mean():.2f}")
    ft = M.fluctuation_test(s, (b - b.mean()) * s + rng.standard_normal(4000))
    check("Fluctuation test: flags the break and dates it near the true point", ft["p"] < 0.01 and abs(ft["break_pos"] - 2000) < 400, f"position {ft['break_pos']}")
    # model-free checks
    sc = R.surrogate_ccf_test(xs, ys, 8, 300)
    check("Surrogate test: finds lag 2 on the lead side only", sc["lead_lag"] == 2 and sc["p_lead"] < 0.01 and sc["p_follow"] > 0.01,
          f"p {sc['p_lead']:.3f} / {sc['p_follow']:.3f}")
    slow = pd.Series(np.convolve(rng.standard_normal(n), np.ones(10) / 10, "same"))
    cp = R.coherence_phase(slow, slow.shift(3).fillna(0) + 0.05 * rng.standard_normal(n))["bands"]
    lead = float(cp.loc[cp["band"] == "20-60", "lead"].iloc[0])
    check("Coherence/phase: a 3-period delay is read as a lead of about 3", abs(lead - 3) < 0.5, f"{lead:.2f}")
    # network: A leads B leads C
    a = rng.standard_normal(n)
    bser = 0.3 * np.r_[0, a[:-1]] + rng.standard_normal(n)
    cser = 0.3 * np.r_[0, bser[:-1]] + rng.standard_normal(n)
    _, nodes = lead_lag_network(pd.DataFrame(dict(A=a, B=bser, C=cser)), ["A", "B", "C"], max_lag=3)
    check("Network: ranks a chain A -> B -> C in the right order", list(nodes["series"]) == ["A", "B", "C"], str(list(nodes["series"])))


def main():
    rng = np.random.default_rng(0)
    n = 1500
    x = pd.Series(rng.standard_normal(n))
    y = pd.Series(0.2 * x.shift(2).fillna(0) + rng.standard_normal(n) * (1 + 0.5 * np.abs(x)))
    try:
        import statsmodels.api as sm
        from statsmodels.stats.multitest import multipletests
        from statsmodels.tsa.stattools import grangercausalitytests
        have_sm = True
    except Exception as exc:
        have_sm = False
        print(f"statsmodels not available ({exc}); cross-checks skipped")

    if have_sm:
        frame, x_cols, other = S.design(y, x, range(1, 4), (1,), None)
        cols = other + x_cols
        mine = S.ols(frame["y"].to_numpy(), frame[cols].to_numpy(), hac_lags=5)
        ref = sm.OLS(frame["y"].to_numpy(), frame[cols].to_numpy()).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        check("OLS coefficients match statsmodels", np.allclose(mine["beta"], ref.params, atol=1e-10))
        check("Newey-West standard errors match statsmodels", np.allclose(mine["se"], ref.bse, rtol=1e-6),
              f"max rel diff {np.max(np.abs(mine['se'] / ref.bse - 1)):.2e}")
        mine0 = S.ols(frame["y"].to_numpy(), frame[cols].to_numpy())
        ref0 = sm.OLS(frame["y"].to_numpy(), frame[cols].to_numpy()).fit()
        check("Classical standard errors match statsmodels", np.allclose(mine0["se"], ref0.bse, rtol=1e-8))
        g = S.granger(y, x, fixed_lag=3)
        try:
            ref_g = grangercausalitytests(pd.concat([y, x], axis=1).to_numpy(), maxlag=[3], verbose=False)
        except TypeError:
            ref_g = grangercausalitytests(pd.concat([y, x], axis=1).to_numpy(), maxlag=[3])
        f_ref, p_ref = ref_g[3][0]["ssr_ftest"][0], ref_g[3][0]["ssr_ftest"][1]
        check("Granger F-test matches statsmodels", abs(g["f"] - f_ref) < 1e-6 * max(1, abs(f_ref)) and abs(g["p"] - p_ref) < 1e-8,
              f"F {g['f']:.4f} vs {f_ref:.4f}")
        p = rng.uniform(size=40) ** 2
        check("Benjamini-Hochberg q-values match statsmodels", np.allclose(S.fdr_bh(p), multipletests(p, method="fdr_bh")[1]))
        st = S.stationarity(pd.Series(np.cumsum(rng.standard_normal(2000))))
        st2 = S.stationarity(pd.Series(rng.standard_normal(2000)))
        check("ADF separates a random walk from noise", st["adf_p"] > 0.05 and st2["adf_p"] < 0.01,
              f"walk p={st['adf_p']:.3f}, noise p={st2['adf_p']:.4f}")

    ccf = S.cross_correlation(x, y, 6)
    lag, corr, _ = S.best_lag(ccf, "lead")
    check("Cross-correlation finds the planted lag (2)", lag == 2, f"found {lag}, corr {corr:.3f}")
    g = S.granger(y, x, max_lag=6)
    check("Granger test detects the planted relationship", g["p_robust"] < 0.001 and g["lag"] >= 2, f"lag {g['lag']}, p {g['p_robust']:.2e}")
    lr = S.lagged_regression(y, x, 5)
    check("Lagged regression puts the largest t-stat at lag 2", lr["top_lag"] == 2, f"t = {lr['top_t']:.1f}")
    xs, ys = make_synthetic(rng.standard_normal(4000), rng.standard_normal(4000), 3, 0.12, rng)
    d = detect_all(xs, ys, 10, 252)
    check("All four methods recover a planted lag of 3", all(sig and k == 3 for sig, k in d.values()), str(d))
    xs, ys = make_synthetic(rng.standard_normal(4000), rng.standard_normal(4000), 3, 0.0, rng)
    d0 = detect_all(xs, ys, 10, 252)
    check("No method raises more than one false alarm on unrelated data", sum(sig for sig, _ in d0.values()) <= 1, str(d0))
    cal = pd.bdate_range("2015-01-01", "2019-12-31")
    rd = roll_days("cl", cal)
    check("WTI roll calendar has 12 rolls a year, around the 20th-23rd",
          len(rd) in (59, 60) and all(18 <= d.day <= 27 for d in rd), f"{len(rd)} rolls")
    check("Grain roll calendar has 5 rolls a year", len(roll_days("grain_cw", cal)) == 25)

    model_checks(rng, have_sm)

    if C.DB_PATH.exists():
        from . import data as D
        r = D.load_returns(mask_rolls=True)
        p = D.load_prices()
        check("Database: no infinite returns", bool(np.isfinite(r.to_numpy()[~np.isnan(r.to_numpy())]).all()))
        secs = [s for s in C.SECTORS if s in r.columns]
        big = float(r[secs].abs().max().max())
        check("Database: sector daily returns are plausible (all under 30%)", big < 0.30, f"largest {big:.1%}")
        check("Database: dates are unique and sorted", bool(r.index.is_monotonic_increasing and r.index.is_unique))
        check("Database: at least 8 sector ETFs and 6 commodities present",
              len(secs) >= 8 and sum(c in r.columns for c in C.COMMODITIES) >= 6)
        if "XLE" in r.columns and "WTI" in r.columns:
            c0 = r["XLE"].corr(r["WTI"])
            check("Database: energy stocks and crude oil move together (same-day correlation above 0.2)", c0 > 0.2, f"{c0:.2f}")
        print(f"database: {len(p)} trading days, {p.index[0].date()} to {p.index[-1].date()}")
    ok = all(RESULTS)
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
