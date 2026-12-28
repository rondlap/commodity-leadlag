"""Robustness checks: does the scan's answer survive different reasonable choices?

Every commodity-sector pair is re-tested (Granger causality in both directions, robust
Wald test, Benjamini-Hochberg false-discovery control within each frequency and target)
under alternative settings:

    baseline        roll days masked, lagged controls, full sample, lag length by BIC
    no_mask         futures roll days left in
    no_controls     no lagged market, dollar, VIX or rate controls
    fixed_lag       lag length fixed (5 days, 4 weeks, 2 months) instead of chosen by BIC
    winsorized      returns clipped at their 0.5% and 99.5% quantiles (outliers tamed)
    ex_2020         calendar year 2020 removed (COVID crash and negative WTI)
    pre_2008        1998-2007 only
    2008_2019       2008-2019 only
    post_2020       2020-2026 only

A second block checks the OPEC event result: the full verified calendar, the original
landmark list, the subsets before and after 2020, and a placebo test that draws the same
number of random trading days many times to see how often chance produces a delayed
drift as large as the one on OPEC days.

Run:  python -m leadlag.robustness
"""
import argparse
import time

import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from . import events as E
from . import pipeline as P
from . import stats as S

FIXED = {"D": 5, "W": 4, "M": 2}

VARIANTS = {
    "baseline": dict(label="Baseline (as in the scan)"),
    "no_mask": dict(label="Roll days not masked", mask=False),
    "no_controls": dict(label="No lagged controls", controls=False),
    "fixed_lag": dict(label="Fixed lag length, not BIC", fixed=True),
    "winsorized": dict(label="Outliers clipped (0.5% tails)", winsor=0.005),
    "ex_2020": dict(label="Calendar 2020 removed", drop=("2020-01-01", "2020-12-31")),
    "pre_2008": dict(label="1998-2007 only", window=("1998-01-01", "2007-12-31")),
    "2008_2019": dict(label="2008-2019 only", window=("2008-01-01", "2019-12-31")),
    "post_2020": dict(label="2020 onward only", window=("2020-01-01", "2100-01-01")),
}


def _prepare(returns, v):
    r = returns
    if v.get("window"):
        a, b = v["window"]
        r = r.loc[a:b]
    if v.get("drop"):
        a, b = v["drop"]
        r = r[(r.index < a) | (r.index > b)]
    if v.get("winsor"):
        q = v["winsor"]
        r = r.apply(lambda s: s.clip(s.quantile(q), s.quantile(1 - q)))
    return r


def scan_variant(key, ret_masked, ret_raw, progress=print):
    v = VARIANTS[key]
    base = ret_raw if v.get("mask") is False else ret_masked
    r = _prepare(base, v)
    rows = []
    for freq, f in C.FREQ.items():
        rd = S.aggregate(r, freq)
        ctrl_all = P.controls_frame(rd) if v.get("controls", True) else None
        for target in C.TARGETS:
            for c in C.COMMODITIES:
                if c not in rd.columns:
                    continue
                for s in C.SECTORS:
                    if s not in rd.columns:
                        continue
                    x, y = rd[c], P.target_series(rd, s, target)
                    n = int(pd.concat([x, y], axis=1).dropna().shape[0])
                    if n < f["min_obs"]:
                        continue
                    fl = FIXED[freq] if v.get("fixed") else None
                    try:
                        g = S.granger(y, x, f["max_lag"], ctrl_all, fixed_lag=fl)
                        gr = S.granger(x, y, f["max_lag"], ctrl_all, fixed_lag=fl)
                    except Exception:
                        continue
                    if not g or not gr:
                        continue
                    rows.append(dict(variant=key, freq=freq, target=target, commodity=c, sector=s, n=n,
                                     lag=g["lag"], p=g["p_robust"], rev_p=gr["p_robust"], sum_beta=g["sum_beta"]))
        progress(f"  {key}: {C.FREQ[freq]['label'].lower()} done")
    df = pd.DataFrame(rows)
    if len(df):
        df["q"], df["rev_q"], df["bonf"] = np.nan, np.nan, np.nan
        for _, idx in df.groupby(["freq", "target"]).groups.items():
            df.loc[idx, "q"] = S.fdr_bh(df.loc[idx, "p"])
            df.loc[idx, "rev_q"] = S.fdr_bh(df.loc[idx, "rev_p"])
            df.loc[idx, "bonf"] = S.bonferroni(df.loc[idx, "p"])
    return df


def summarise(pairs):
    out = []
    for (v, freq, target), d in pairs.groupby(["variant", "freq", "target"], sort=False):
        out.append(dict(variant=v, label=VARIANTS[v]["label"], freq=freq, target=target, pairs=len(d),
                        raw5=int((d["p"] < 0.05).sum()), expected=round(0.05 * len(d), 1),
                        fdr=int((d["q"] < 0.10).sum()), bonf=int((d["bonf"] < 0.05).sum()),
                        rev_fdr=int((d["rev_q"] < 0.10).sum()),
                        survivors="; ".join(f"{r.commodity}>{r.sector}" for r in d[d["q"] < 0.10].sort_values("q").itertuples())))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------
# OPEC event robustness
# --------------------------------------------------------------------------
def _drift(y, x, flags, h=5):
    lp = E.local_projection(y, x, flags, h)
    if not len(lp):
        return None
    dr = lp[(lp["kind"] == "drift") & (lp["h"] == lp["h"].max())].iloc[0]
    d0 = lp[(lp["kind"] == "day") & (lp["h"] == 0)].iloc[0]
    z = dr["b_event"] / dr["se_event"] if dr["se_event"] > 0 else np.nan
    return dict(n_events=int(dr["n_events"]), same_day=float(d0["b_event"]), drift=float(dr["b_event"]),
                se=float(dr["se_event"]), z=float(z), drift_normal=float(dr["b_normal"]))


def _flags_from(dates, cal):
    d = pd.to_datetime(pd.Series(dates)).dropna()
    pos = cal.searchsorted(d.to_numpy())
    pos = pos[pos < len(cal)]
    f = pd.Series(False, index=cal)
    f.iloc[sorted(set(pos))] = True
    return f


def opec_checks(ret, n_placebo=2000, seed=11, progress=print):
    cal = ret.index
    cal_df = pd.read_csv(C.EVENTS_DIR / "opec_meetings.csv")
    cal_df["date"] = pd.to_datetime(cal_df["date"])
    sets = {
        "all": ("Full verified calendar", cal_df["date"]),
        "landmark": ("Original 34 landmark decisions", cal_df.loc[cal_df["set"] == "landmark", "date"]),
        "pre2020": ("Decisions before 2020", cal_df.loc[cal_df["date"] < "2020-01-01", "date"]),
        "from2020": ("Decisions from 2020", cal_df.loc[cal_df["date"] >= "2020-01-01", "date"]),
        "ex2020": ("Excluding 2020", cal_df.loc[cal_df["date"].dt.year != 2020, "date"]),
    }
    rows = []
    for tgt in ("raw", "excess"):
        y = P.target_series(ret, "XLE", tgt)
        for k, (lab, dates) in sets.items():
            r = _drift(y, ret["WTI"], _flags_from(dates, cal))
            if r:
                rows.append(dict(kind="subset", key=k, label=lab, target=tgt, **r))
    # Placebo: same number of random trading days, drawn from the days the WTI-XLE pair is observed
    pair = pd.concat([ret["WTI"], ret["XLE"]], axis=1).dropna().index
    pair = pair[(pair >= "2000-01-01") & (pair <= pair[-6])]
    flags_all = _flags_from(cal_df["date"], cal)
    n_ev = int(flags_all.loc[pair].sum())
    y = P.target_series(ret, "XLE", "raw")
    obs = _drift(y, ret["WTI"], flags_all)
    rng = np.random.default_rng(seed)
    zs, drifts = [], []
    t0 = time.time()
    for i in range(n_placebo):
        pick = rng.choice(len(pair), size=n_ev, replace=False)
        f = pd.Series(False, index=cal)
        f.loc[pair[pick]] = True
        r = _drift(y, ret["WTI"], f)
        if r:
            zs.append(r["z"])
            drifts.append(r["drift"])
        if i and i % 500 == 0:
            progress(f"  placebo {i}/{n_placebo} ({time.time() - t0:.0f} s)")
    zs, drifts = np.array(zs), np.array(drifts)
    p_two = float((np.abs(zs) >= abs(obs["z"])).mean())
    p_drift = float((drifts >= obs["drift"]).mean()) if obs["drift"] > 0 else float((drifts <= obs["drift"]).mean())
    rows.append(dict(kind="placebo", key="placebo", label=f"{len(zs)} random sets of {n_ev} trading days", target="raw",
                     n_events=n_ev, same_day=np.nan, drift=float(np.mean(drifts)), se=float(np.std(drifts)),
                     z=float(np.mean(zs)), drift_normal=np.nan, p_placebo_z=p_two, p_placebo_drift=p_drift,
                     obs_z=obs["z"], obs_drift=obs["drift"], z_95=float(np.quantile(np.abs(zs), 0.95))))
    return pd.DataFrame(rows), pd.DataFrame(dict(z=zs, drift=drifts))


def run(db_path=C.DB_PATH, progress=print, variants=None, n_placebo=2000):
    ret_m = D.load_returns(db_path, mask_rolls=True)
    ret_r = D.load_returns(db_path, mask_rolls=False)
    all_pairs = []
    for k in (variants or VARIANTS):
        t = time.time()
        progress(f"variant {k}")
        df = scan_variant(k, ret_m, ret_r, progress)
        all_pairs.append(df)
        progress(f"  {k}: {len(df)} tests in {time.time() - t:.0f} s")
    pairs = pd.concat(all_pairs, ignore_index=True)
    summ = summarise(pairs)
    D.write_table(pairs, "robust_pairs", db_path)
    D.write_table(summ, "robust_summary", db_path)
    progress("OPEC event checks")
    op, placebo = opec_checks(ret_m, n_placebo=n_placebo, progress=progress)
    D.write_table(op, "opec_robust", db_path)
    D.write_table(placebo, "opec_placebo", db_path)
    return summ, op


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo", type=int, default=2000)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    s, o = run(variants=a.only, n_placebo=a.placebo)
    pd.set_option("display.width", 250)
    print(s.drop(columns=["survivors"]).to_string())
    print(o.to_string())
