"""Run every method on every commodity-sector pair and store the results.

Outputs (SQLite tables):
    pair_summary   one row per (frequency, target, commodity, sector)
    stationarity   ADF / KPSS for every series, in levels and in returns
    synthetic_mc   Monte Carlo validation of the four methods
    results_meta   when and how the scan was run
    model_summary  the lead-lag model fitted to every pair (run_model_scan)
    model_mc       Monte Carlo validation of the model's detection rules
    network_edges  directed lead-lag strength for every ordered pair of series
    network_nodes  net-lead ranking of every series
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import stats as S
from .synthetic import monte_carlo


def target_series(returns: pd.DataFrame, sector: str, target: str) -> pd.Series:
    y = returns[sector]
    if target == "excess":
        y = y - returns["SPX"]
    return y


def controls_frame(returns: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in C.REGRESSION_CONTROLS if c in returns.columns]
    return returns[cols]


def analyse_pair(rd: pd.DataFrame, commodity: str, sector: str, freq: str, target: str, full=True) -> dict | None:
    """All summary statistics for one pair. rd = returns already aggregated to `freq`."""
    f = C.FREQ[freq]
    x = rd[commodity]
    y = target_series(rd, sector, target)
    both = pd.concat([x, y], axis=1).dropna()
    if len(both) < f["min_obs"]:
        return None
    ctrl = controls_frame(rd)
    row = dict(freq=freq, target=target, commodity=commodity, sector=sector, n=len(both),
               start=both.index[0].strftime("%Y-%m-%d"), end=both.index[-1].strftime("%Y-%m-%d"))
    ccf = S.cross_correlation(x, y, f["ccf_lag"])
    row["corr0"] = float(ccf.loc[ccf["lag"] == 0, "corr"].iloc[0])
    row["ccf_lead_lag"], row["ccf_lead_corr"], row["ccf_lead_p"] = S.best_lag(ccf, "lead")
    row["ccf_follow_lag"], row["ccf_follow_corr"], row["ccf_follow_p"] = S.best_lag(ccf, "follow")
    g = S.granger(y, x, f["max_lag"], ctrl)
    gr = S.granger(x, y, f["max_lag"], ctrl)
    row.update(gc_lag=g["lag"] if g else np.nan, gc_p=g["p"] if g else np.nan,
               gc_p_robust=g["p_robust"] if g else np.nan, gc_sum_beta=g["sum_beta"] if g else np.nan,
               rev_lag=gr["lag"] if gr else np.nan, rev_p_robust=gr["p_robust"] if gr else np.nan)
    lr = S.lagged_regression(y, x, f["reg_lags"], ctrl)
    if lr:
        row.update(lr_sum_beta=lr["sum_beta"], lr_sum_t=lr["sum_beta"] / lr["sum_se"] if lr["sum_se"] > 0 else np.nan,
                   lr_p=lr["p_joint"], lr_top_lag=lr["top_lag"], lr_top_t=lr["top_t"],
                   lr_r2=lr["r2"], lr_incr_r2=lr["incr_r2"])
    if full:
        wf = S.walk_forward(y, x, f["reg_lags"], ctrl, 1, f["min_train"], f["refit"])
        if wf:
            row.update(oos_n=wf["n_oos"], oos_r2_vs_control=wf["oos_r2_vs_control"],
                       oos_r2_vs_mean=wf["oos_r2_vs_mean"], cw_p=wf["cw_p"],
                       hit_full=wf["hit_full"], hit_control=wf["hit_control"])
        rs = S.rolling_lag_stats(y, x, f["reg_lags"], f["roll_window"], f["roll_step"])
        if len(rs) and lr:
            sign = np.sign(lr["sum_beta"])
            row.update(roll_windows=len(rs), roll_same_sign=float((np.sign(rs["sum_beta"]) == sign).mean()),
                       roll_sig_share=float((rs["p_joint"] < 0.05).mean()))
        sp = S.subperiod_table(y, x, f["reg_lags"], C.SUBPERIODS)
        if len(sp) and lr:
            row.update(sub_periods=len(sp), sub_same_sign=float((np.sign(sp["sum_beta"]) == np.sign(lr["sum_beta"])).mean()))
    return row


def grade(df: pd.DataFrame) -> pd.DataFrame:
    """Multiple-testing correction and the shortlist verdict.

    Evidence checks for 'commodity leads sector':
      A  significant after false-discovery control (BH q < 0.10 on the robust Granger test)
      B  stable: lag coefficient keeps its sign in at least 60% of rolling windows
      C  useful out of sample: adding the commodity lowers forecast error (OOS R2 > 0)
    """
    df = df.copy()
    df["gc_q"] = np.nan
    df["gc_bonf"] = np.nan
    df["rev_q"] = np.nan
    for _, idx in df.groupby(["freq", "target"]).groups.items():
        df.loc[idx, "gc_q"] = S.fdr_bh(df.loc[idx, "gc_p_robust"])
        df.loc[idx, "gc_bonf"] = S.bonferroni(df.loc[idx, "gc_p_robust"])
        df.loc[idx, "rev_q"] = S.fdr_bh(df.loc[idx, "rev_p_robust"])
    a = (df["gc_q"] < 0.10)
    b = (df.get("roll_same_sign", pd.Series(np.nan, index=df.index)) >= 0.60)
    c = (df.get("oos_r2_vs_control", pd.Series(np.nan, index=df.index)) > 0)
    df["check_fdr"], df["check_stable"], df["check_oos"] = a.astype(int), b.astype(int), c.astype(int)
    score = df["check_fdr"] + df["check_stable"] + df["check_oos"]
    df["checks_passed"] = score
    df["verdict"] = np.select([a & b & c, a & (b | c), a], ["Strong", "Moderate", "Fragile"], default="No evidence")
    hyp = [C.HYPOTHESES.get((r.commodity, r.sector), ("none", ""))[0] for r in df.itertuples()]
    df["hypothesis"] = hyp
    return df


def run_all(db_path=C.DB_PATH, progress=print, n_sims=100, mask_rolls=True) -> pd.DataFrame:
    returns = D.load_returns(db_path, mask_rolls=mask_rolls)
    prices = D.load_prices(db_path)
    comms = [c for c in C.COMMODITIES if c in returns.columns and returns[c].notna().sum() > 300]
    secs = [s for s in C.SECTORS if s in returns.columns and returns[s].notna().sum() > 300]
    rows = []
    total = len(C.FREQ) * len(C.TARGETS) * len(comms) * len(secs)
    done = 0
    for freq in C.FREQ:
        rd = S.aggregate(returns, freq)
        for target in C.TARGETS:
            for c in comms:
                for s in secs:
                    try:
                        r = analyse_pair(rd, c, s, freq, target)
                    except Exception as exc:  # never let one pair stop the scan
                        progress(f"  ! {c}-{s} {freq}/{target}: {exc}")
                        r = None
                    if r:
                        rows.append(r)
                    done += 1
            progress(f"scan {C.FREQ[freq]['label'].lower()} / {target}: {done}/{total} pairs")
    summary = grade(pd.DataFrame(rows))
    D.write_table(summary, "pair_summary", db_path)

    progress("stationarity tests")
    st_rows = []
    meta = C.all_series()
    for sid in prices.columns:
        if sid == "USREC":
            continue
        lv = S.stationarity(prices[sid])
        ch = S.stationarity(returns[sid]) if sid in returns.columns else {}
        st_rows.append(dict(series_id=sid, name=meta[sid]["name"], kind=meta[sid]["kind"],
                            level_adf_p=lv["adf_p"], level_kpss_p=lv["kpss_p"],
                            level_verdict=S.stationarity_verdict(lv["adf_p"], lv["kpss_p"]),
                            change_adf_p=ch.get("adf_p", np.nan), change_kpss_p=ch.get("kpss_p", np.nan),
                            change_verdict=S.stationarity_verdict(ch.get("adf_p", np.nan), ch.get("kpss_p", np.nan)),
                            n=lv["n"]))
    D.write_table(pd.DataFrame(st_rows), "stationarity", db_path)

    progress(f"synthetic validation ({n_sims} simulations per cell)")
    cx = "WTI" if "WTI" in comms else comms[0]
    sy = "XLI" if "XLI" in secs else secs[0]
    pair = pd.concat([returns[cx], returns[sy]], axis=1).dropna()
    mc = monte_carlo(pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy(), n_sims=n_sims)
    mc["base_commodity"], mc["base_sector"], mc["n_obs"] = cx, sy, len(pair)
    D.write_table(mc, "synthetic_mc", db_path)

    kv = dict(run_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              pairs=str(len(summary)), mask_rolls=str(int(mask_rolls)), n_sims=str(n_sims))
    D.write_table(pd.DataFrame(dict(key=list(kv), value=list(kv.values()))), "results_meta", db_path)
    progress(f"done: {len(summary)} pair results stored")
    return summary


# --------------------------------------------------------------------------
# The lead-lag model on every pair
# --------------------------------------------------------------------------
def grade_model(df: pd.DataFrame, q_level: float = 0.10) -> pd.DataFrame:
    """False-discovery control across the scan, then the model's verdict.

    Within each (frequency, target) family the robust Granger p-values of both
    directions are converted to Benjamini-Hochberg q-values. A pair counts as a
    detection when its forward q-value is below `q_level`; the four supporting
    checks (impulse response, lag posterior, out-of-sample, stability) set the grade.
    """
    df = df.copy()
    df["gx_q"], df["gy_q"] = np.nan, np.nan
    for _, idx in df.groupby(["freq", "target"]).groups.items():
        df.loc[idx, "gx_q"] = S.fdr_bh(df.loc[idx, "gx_p"])
        df.loc[idx, "gy_q"] = S.fdr_bh(df.loc[idx, "gy_p"])
    fwd, rev = df["gx_q"] < q_level, df["gy_q"] < q_level
    inst = df["instant_p"] < 0.05
    df["check_granger"] = fwd.astype(int)
    support = df[["check_irf", "check_bayes", "check_oos", "check_stable"]].sum(axis=1)
    df["checks_passed"] = df["check_granger"] + support
    df["grade"] = np.select([fwd & (support >= 3), fwd & (support == 2), fwd | ((df["check_irf"] == 1) & (df["check_bayes"] == 1))],
                            ["Strong", "Moderate", "Tentative"], default="Not detected")
    df["direction_code"] = np.select([fwd & rev, fwd, rev, inst], ["feedback", "x_leads", "y_leads", "contemporaneous"], default="none")
    df["direction"] = df["direction_code"].map({"feedback": "Feedback (each leads the other)", "x_leads": "Commodity leads",
                                                "y_leads": "Sector leads", "contemporaneous": "Same-period only", "none": "No relationship"})
    df["hypothesis"] = [C.HYPOTHESES.get((r.commodity, r.sector), ("none", ""))[0] for r in df.itertuples()]
    return df


def model_monte_carlo(x, y_base, lags=(1, 3, 5), strengths=(0.0, 0.02, 0.04, 0.07, 0.10), n_sims=40, max_lag=10, seed=23) -> pd.DataFrame:
    """Planted-lag validation of the model's three detection rules (same recipe as synthetic.py)."""
    from . import model as M
    from .synthetic import make_synthetic
    rng = np.random.default_rng(seed)
    ok = ~(np.isnan(x) | np.isnan(y_base))
    x, y_base = x[ok], y_base[ok]
    rules = ["Model: robust Granger test", "Model: impulse-response bootstrap", "Model: lag posterior"]
    rows = []
    for L in lags:
        for s in strengths:
            hit = {r: 0 for r in rules}
            right = {r: 0 for r in rules}
            for i in range(n_sims):
                xs, ys = make_synthetic(x, y_base, L, s, rng)
                res = M.fit(pd.Series(xs), pd.Series(ys), spec=M.ModelSpec(max_lag=max_lag, n_boot=100, tvp=False, oos=False, garch=True, seed=i))
                sig = {rules[0]: res.granger["xy"]["p_robust"] < 0.05, rules[1]: res.irf["xy"]["delayed_pure_p"] < 0.05,
                       rules[2]: res.posterior["xy"]["p_lead"] >= 0.5}
                lag = {rules[0]: int(np.argmax(np.abs(res.granger["xy"]["t"])) + 1), rules[1]: res.irf["xy"]["peak_lag"],
                       rules[2]: res.posterior["xy"]["mode"]}
                for r in rules:
                    hit[r] += bool(sig[r])
                    right[r] += bool(sig[r] and lag[r] == L)
            for r in rules:
                rows.append(dict(true_lag=L, strength=s, method=r, n_sims=n_sims, detect_rate=hit[r] / n_sims, correct_rate=right[r] / n_sims))
    return pd.DataFrame(rows)


def run_network(db_path=C.DB_PATH, progress=print, mask_rolls=True):
    from .network import lead_lag_network
    returns = D.load_returns(db_path, mask_rolls=mask_rolls)
    series = [s for s in list(C.COMMODITIES) + list(C.SECTORS) + ["SPX", "DXY"] if s in returns.columns and returns[s].notna().sum() > 300]
    all_e, all_n = [], []
    for setting, ctrl in (("raw", None), ("market-adjusted", controls_frame(returns))):
        progress(f"lead-lag network ({setting}): {len(series)} series, {len(series) * (len(series) - 1)} directed pairs")
        e, nd = lead_lag_network(returns, series, ctrl, C.FREQ["D"]["reg_lags"])
        e["setting"], nd["setting"] = setting, setting
        all_e.append(e)
        all_n.append(nd)
    D.write_table(pd.concat(all_e, ignore_index=True), "network_edges", db_path)
    D.write_table(pd.concat(all_n, ignore_index=True), "network_nodes", db_path)


def run_model_scan(db_path=C.DB_PATH, progress=print, n_boot=200, n_sims=40, mask_rolls=True) -> pd.DataFrame:
    """Fit the lead-lag model to every commodity-sector pair at every frequency and target."""
    import warnings

    from .detector import spec_for
    from . import model as M
    warnings.simplefilter("ignore")
    returns = D.load_returns(db_path, mask_rolls=mask_rolls)
    comms = [c for c in C.COMMODITIES if c in returns.columns and returns[c].notna().sum() > 300]
    secs = [s for s in C.SECTORS if s in returns.columns and returns[s].notna().sum() > 300]
    rows = []
    for freq in C.FREQ:
        rd = S.aggregate(returns, freq)
        ctrl = controls_frame(rd)
        spec = spec_for(freq, n_boot)
        for target in C.TARGETS:
            for c in comms:
                for s in secs:
                    x, y = rd[c], target_series(rd, s, target)
                    if len(pd.concat([x, y], axis=1).dropna()) < C.FREQ[freq]["min_obs"]:
                        continue
                    try:
                        r = M.fit(x, y, ctrl, spec, c, s).row()
                    except Exception as exc:  # never let one pair stop the scan
                        progress(f"  ! model {c}-{s} {freq}/{target}: {exc}")
                        continue
                    r.update(freq=freq, target=target, commodity=c, sector=s)
                    rows.append(r)
            progress(f"model scan {C.FREQ[freq]['label'].lower()} / {target}: {len(rows)} fits so far")
    summary = grade_model(pd.DataFrame(rows))
    D.write_table(summary, "model_summary", db_path)
    run_network(db_path, progress, mask_rolls)
    if n_sims > 0:
        progress(f"model validation ({n_sims} simulations per cell)")
        cx = "WTI" if "WTI" in comms else comms[0]
        sy = "XLI" if "XLI" in secs else secs[0]
        pair = pd.concat([returns[cx], returns[sy]], axis=1).dropna()
        mc = model_monte_carlo(pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy(), n_sims=n_sims)
        mc["base_commodity"], mc["base_sector"], mc["n_obs"] = cx, sy, len(pair)
        D.write_table(mc, "model_mc", db_path)
    kv = dict(run_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), fits=str(len(summary)), n_boot=str(n_boot), n_sims=str(n_sims))
    D.write_table(pd.DataFrame(dict(key=list(kv), value=list(kv.values()))), "model_meta", db_path)
    progress(f"done: {len(summary)} model fits stored")
    return summary
