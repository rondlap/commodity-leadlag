"""Commodity Lead-Lag Diagnostic Platform - Streamlit application.

Run with:  streamlit run app.py
"""
import math
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import sys as _sys
from pathlib import Path as _Path


def _fresh_leadlag():
    """Streamlit (and Streamlit Cloud after a git pull) re-runs app.py but keeps the leadlag
    modules it imported earlier. If any leadlag file changed since then, drop them all so the
    new code is imported together, never a mix of old and new."""
    files = sorted((_Path(__file__).parent / "leadlag").glob("*.py"))
    sig = tuple((f.name, f.stat().st_mtime_ns, f.stat().st_size) for f in files)
    if getattr(_sys, "_leadlag_sig", None) != sig:
        for name in [m for m in _sys.modules if m == "leadlag" or m.startswith("leadlag.")]:
            del _sys.modules[name]
        _sys._leadlag_sig = sig


_fresh_leadlag()
from leadlag import config as C
from leadlag import data as D
from leadlag import events as E
from leadlag import pipeline as P
from leadlag import regimes as R
from leadlag import stats as S
from leadlag import synthetic as SY
from leadlag.glossary import G
from leadlag.model_page import page_model
from leadlag.map_page import page_map
from leadlag.shock_lab import page_shock
from leadlag.panels import heat_lens, lag_scrubber
from leadlag.ui import (AQUA, BLUE, COMMODITY_COLORS, CSS, DIVERGING, GRAY, INK, MUTED, ORANGE, RED, SECTOR_COLORS,
                        SEQUENTIAL, SERIES, chance_words, explain_body, explain_btn, fmt_num, fmt_p, fmt_pct, page_title,
                        pill, show_df, show_fig, stat, style, ticker_html)

st.set_page_config(page_title="Commodity Lead-Lag Diagnostic Platform", page_icon=str(C.ROOT / "static" / "favicon.png") if (C.ROOT / "static" / "favicon.png").exists() else None, layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

PAGES = ["Overview", "Data and cleaning", "Pair explorer", "Lead-lag model", "Shock lab", "Relationship map", "Scan and findings",
         "Method validation", "Literature check", "Formula library"]


# --------------------------------------------------------------------------
# Cached loaders (the database file's modification time is part of every key)
# --------------------------------------------------------------------------
def db_stamp():
    p = C.DB_PATH.current()
    return f"{p}|{os.path.getmtime(p) if p.exists() else 0.0}"


SNAP_OPT, LATEST_OPT = "Snapshot", "Latest"


def choose_dataset():
    """Point this session at the latest data or the frozen research snapshot, and fetch newer
    data in the background (see leadlag/updater.py)."""
    import threading
    from leadlag import updater as U
    if not st.session_state.get("_update_started"):
        st.session_state["_update_started"] = True
        threading.Thread(target=U.ensure_latest, daemon=True).start()
    if st.session_state.get("dataset") == SNAP_OPT and C.SNAPSHOT_DB.exists():
        C.DB_PATH.use(C.SNAPSHOT_DB)
    else:
        C.DB_PATH.use(U.latest_path())


@st.cache_data(show_spinner=False)
def load_returns(stamp, mask):
    return D.load_returns(C.DB_PATH, mask_rolls=mask)


@st.cache_data(show_spinner=False)
def load_prices(stamp):
    return D.load_prices(C.DB_PATH)


@st.cache_data(show_spinner=False)
def load_table(stamp, name):
    return D.read_table(name, C.DB_PATH) if D.has_table(name, C.DB_PATH) else pd.DataFrame()


@st.cache_data(show_spinner=False)
def agg_returns(stamp, mask, freq):
    return S.aggregate(load_returns(stamp, mask), freq)


def pair_series(stamp, mask, freq, target, c, s):
    rd = agg_returns(stamp, mask, freq)
    return rd[c], P.target_series(rd, s, target), P.controls_frame(rd)


@st.cache_data(show_spinner=False)
def c_ccf(stamp, mask, freq, target, c, s, L):
    x, y, _ = pair_series(stamp, mask, freq, target, c, s)
    return S.cross_correlation(x, y, L)


@st.cache_data(show_spinner=False)
def c_granger(stamp, mask, freq, target, c, s, L, use_ctrl, reverse):
    x, y, ctrl = pair_series(stamp, mask, freq, target, c, s)
    ctrl = ctrl if use_ctrl else None
    return S.granger(x, y, L, ctrl) if reverse else S.granger(y, x, L, ctrl)


@st.cache_data(show_spinner=False)
def c_lagreg(stamp, mask, freq, target, c, s, K, use_ctrl):
    x, y, ctrl = pair_series(stamp, mask, freq, target, c, s)
    return S.lagged_regression(y, x, K, ctrl if use_ctrl else None)


@st.cache_data(show_spinner=False)
def c_walk(stamp, mask, freq, target, c, s, K, use_ctrl):
    x, y, ctrl = pair_series(stamp, mask, freq, target, c, s)
    f = C.FREQ[freq]
    return S.walk_forward(y, x, K, ctrl if use_ctrl else None, 1, f["min_train"], f["refit"])


@st.cache_data(show_spinner=False)
def c_rollstats(stamp, mask, freq, target, c, s, K, window, step):
    x, y, _ = pair_series(stamp, mask, freq, target, c, s)
    return S.rolling_lag_stats(y, x, K, window, step)


@st.cache_data(show_spinner=False)
def c_subperiods(stamp, mask, freq, target, c, s, K):
    x, y, _ = pair_series(stamp, mask, freq, target, c, s)
    return S.subperiod_table(y, x, K, C.SUBPERIODS)


@st.cache_data(show_spinner=False)
def c_regimes(stamp, mask, target, c, s, K, regime_name):
    x, y, _ = pair_series(stamp, mask, "D", target, c, s)
    labels = R.build_regimes(load_prices(stamp), c)[regime_name]
    return R.regime_table(y, x, labels, K)


@st.cache_data(show_spinner=False)
def c_events(stamp, mask, target, c, s, ev):
    x, y, _ = pair_series(stamp, mask, "D", target, c, s)
    flags = E.event_flags(x.index)[ev]
    return E.local_projection(y, x, flags, 5), E.event_day_summary(x, flags)


def name_of(sid):
    m = C.all_series()[sid]
    return m["name"]


def sector_label(s):
    return f"{C.SECTORS[s]['name']} ({s})"


# --------------------------------------------------------------------------
# First-run setup and rebuilds
# --------------------------------------------------------------------------
def run_build(demo=False, scan_only=False, sims=100):
    box = st.status("Working...", expanded=True)
    lines = []

    def say(msg):
        lines.append(str(msg))
        box.write(str(msg))

    import shutil
    from leadlag import updater as U
    from leadlag import robustness as R
    source = C.DB_PATH.current()
    if demo:                                   # first-run setup only: build straight into place
        target = source
    else:                                      # build a new copy; the one in use is never touched
        C.LIVE_DB.parent.mkdir(parents=True, exist_ok=True)
        target = C.LIVE_DB.with_suffix(".building.db")
        target.unlink(missing_ok=True)
        if scan_only:
            shutil.copy2(source, target)
            os.chmod(target, 0o644)
    os.environ["LEADLAG_ONLINE_FIRST"] = "1"
    try:
        C.DB_PATH.use(target)
        if not scan_only:
            if demo:
                from leadlag.demo import build_demo_database
                build_demo_database(target, progress=say)
            else:
                D.build_database(target, progress=say)
        P.run_all(target, progress=say, n_sims=sims)
        P.run_model_scan(target, progress=say, n_boot=200, n_sims=min(sims, 40))
        if not demo:
            say("Robustness checks...")
            R.run(target, progress=say, n_placebo=1000)
            ok, why = U.validate(target)
            if not ok:
                raise RuntimeError("The new database failed its checks, so the current one was kept: " + "; ".join(why))
            os.replace(target, C.LIVE_DB)
        box.update(label="Finished", state="complete")
        st.cache_data.clear()
        return True
    except Exception as exc:
        box.update(label="Failed", state="error")
        st.error(f"{exc}")
        return False
    finally:
        C.DB_PATH.use(source)


def setup_screen():
    st.title("Commodity Lead-Lag Diagnostic Platform")
    st.write("The research database has not been built yet. Building downloads about 28 years of daily prices "
             "from Yahoo Finance and FRED, cleans them, and runs every test on every pair. It takes a few minutes.")
    a, b = st.columns(2)
    if a.button("Download real data and build", type="primary"):
        if run_build():
            st.rerun()
    if b.button("Build with simulated demo data (offline)"):
        if run_build(demo=True):
            st.rerun()
    st.stop()


# --------------------------------------------------------------------------
# Page: Overview
# --------------------------------------------------------------------------
def page_overview(stamp, meta):
    from leadlag.story import story
    story(stamp)


def headline_table(stamp):
    summ = load_table(stamp, "pair_summary")
    if not len(summ):
        return
    rows = []
    for tgt, tl in C.TARGETS.items():
        d = summ[(summ["freq"] == "D") & (summ["target"] == tgt)]
        rows.append({"Target": tl, "Pairs tested": len(d),
                     "Significant at 5% before correction": int((d["gc_p_robust"] < 0.05).sum()),
                     "Expected by luck alone": round(0.05 * len(d), 1),
                     "Survive false-discovery control": int((d["gc_q"] < 0.10).sum()),
                     "Strong (all three checks)": int((d["verdict"] == "Strong").sum())})
    st.markdown("**Headline results, daily data.** A pair counts only if it survives false-discovery control across all pairs tested.")
    show_df(pd.DataFrame(rows), key="ov_tab")
    colA, colB = st.columns([1, 5])
    with colA:
        explain_btn("verdict", "What are the checks?")
    with colB:
        explain_btn("fdr", "Why correct for multiple tests?")


def rebuild_panel(stamp, meta):
    st.subheader("Rebuild the database or re-run the scan")
    st.caption(f"Database built {meta.get('built_at', 'n/a')}. Scan run {load_meta_results(stamp).get('run_at', 'n/a')}.")
    from leadlag import updater as U
    if C.DB_PATH.current() == C.SNAPSHOT_DB:
        st.info("You are viewing the frozen research snapshot (data through 25 Nov 2026), which never changes. "
                "Switch the sidebar to Latest to see or rebuild current data.")
        return
    stt = U.status()
    st.markdown(f"New data is built automatically after every U.S. trading day and downloaded here every few hours. "
                f"You are viewing data through **{meta.get('last_date', 'n/a')}**, built {meta.get('built_at', 'n/a')}."
                + (f" The last check for newer data did not get through ({stt['last_error']}); it tries again automatically."
                   if stt.get("last_error") else ""))
    st.caption("You only need the buttons below to rebuild on this computer by hand. A rebuild makes a new copy and checks it; "
               "the data you are viewing is only replaced if every check passes.")
    sims = st.slider("Simulations per cell in the validation study", 20, 400, 100, 20)
    a, b, c = st.columns(3)
    if a.button("Check for new data now"):
        U.ensure_latest(force=True)
        st.cache_data.clear()
        st.rerun()
    if b.button("Rebuild here"):
        if run_build(sims=sims):
            st.rerun()
    if c.button("Re-run the scan only"):
        if run_build(scan_only=True, sims=sims):
            st.rerun()


def load_meta_results(stamp):
    t = load_table(stamp, "results_meta")
    return dict(zip(t["key"], t["value"])) if len(t) else {}


# --------------------------------------------------------------------------
# Page: Data and cleaning
# --------------------------------------------------------------------------
def page_data(stamp, meta):
    page_title("Data and cleaning", "Where every number comes from, and what was done to it.")
    prices = load_prices(stamp)
    series = load_table(stamp, "series")
    t1, t2, t3, t4, t5 = st.tabs(["Series", "Price chart", "Cleaning log", "Stationarity", "Futures rolls"])
    with t1:
        st.caption("Everything in the research database. Commodities are continuous front-month futures from Yahoo Finance; "
                   "sector ETFs are dividend-adjusted closes; yields and the recession flag come from FRED.")
        v = series.rename(columns=dict(series_id="ID", name="Series", kind="Role", source="Source", ticker="Ticker",
                                       transform="Transform", first_date="First date", last_date="Last date",
                                       n_obs="Observations", status="Download"))
        show_df(v[["ID", "Series", "Role", "Source", "Ticker", "Transform", "First date", "Last date", "Observations", "Download"]],
                key="series_tab", height=560)
        explain_btn("log_return", "What do the transforms mean?")
    with t2:
        ids = [c for c in prices.columns if c != "USREC" and prices[c].notna().any()]
        pick = st.multiselect("Series (up to 4)", ids, default=[i for i in ("WTI", "XLE") if i in ids], max_selections=4,
                              format_func=lambda i: f"{i} - {name_of(i)}")
        idx100 = st.toggle("Index each series to 100 at its first shared date", value=True)
        if pick:
            sub = prices[pick].dropna(how="any") if idx100 else prices[pick]
            fig = go.Figure()
            for i, sid in enumerate(pick):
                s = sub[sid].dropna()
                if idx100 and len(s):
                    s = 100 * s / s.iloc[0]
                fig.add_trace(go.Scatter(x=s.index, y=s, name=name_of(sid), mode="lines",
                                         line=dict(color=SERIES[i], width=2),
                                         hovertemplate="%{x|%b %d, %Y}<br>%{y:,.2f}<extra>" + name_of(sid) + "</extra>"))
            if idx100:
                fig.update_yaxes(type="log")
            show_fig(style(fig, 420, ytitle="Indexed to 100 (log scale)" if idx100 else "Level"), "price_chart")
            if not idx100 and len(pick) > 1:
                st.caption("Series with different units share one axis here; switch indexing on to compare them fairly.")
    with t3:
        log = load_table(stamp, "cleaning_log")
        st.caption("Every cleaning step applied when the database was built, and how many observations it touched.")
        labels = dict(drop_off_calendar="Dropped: not a U.S. equity trading day", forward_fill="Short gap carried forward",
                      unfilled_gap="Gap left empty", non_positive_price="Price at or below zero",
                      roll_flag="Contract-switch days flagged")
        if len(log):
            v = log.assign(step=log["step"].map(labels).fillna(log["step"]))
            v.columns = ["Step", "Series", "Detail", "Observations"]
            show_df(v, key="clean_log", height=460)
        st.markdown(
            "**Order of operations**\n"
            "1. Download closes exactly as published and keep them untouched in the `raw` table.\n"
            "2. Use the S&P 500's trading days as the common calendar; observations on other days are dropped.\n"
            "3. Carry a price forward across a gap of at most 2 days (5 for FRED series), never before a series starts or after it ends.\n"
            "4. Convert prices to log returns, and yields and the VIX to daily changes.\n"
            "5. Flag the days a futures series switches contract so their returns can be masked.")
        c1, c2 = st.columns(2)
        with c1:
            explain_btn("nonsync", "A timing caveat: closing times differ")
    with t4:
        stn = load_table(stamp, "stationarity")
        st.caption("Each series is tested twice: as a price level, and after conversion to returns or changes. "
                   "The methods on this platform are only valid on the stationary version.")
        if len(stn):
            v = pd.DataFrame({"Series": stn["name"], "Role": stn["kind"],
                              "Level: ADF p": stn["level_adf_p"].map(fmt_p), "Level: KPSS p": stn["level_kpss_p"].map(fmt_p),
                              "Level verdict": stn["level_verdict"],
                              "Return: ADF p": stn["change_adf_p"].map(fmt_p), "Return: KPSS p": stn["change_kpss_p"].map(fmt_p),
                              "Return verdict": stn["change_verdict"]})
            show_df(v, key="stat_tab", height=560)
            n_ok = int((stn["change_adf_p"] < 0.05).sum())
            st.markdown(f"**Reading.** {n_ok} of {len(stn)} series reject a unit root once converted to returns or changes (ADF p below 0.05).")
        explain_btn("stationarity", "How do I read ADF and KPSS?")
    with t5:
        flags = D.load_roll_flags(C.DB_PATH)
        raw_ret = load_returns(stamp, False)
        rows = []
        for cid in C.COMMODITIES:
            if cid not in raw_ret.columns:
                continue
            r = raw_ret[cid].dropna()
            f = flags[cid].reindex(r.index).fillna(0) == 1
            if f.sum() < 5:
                rows.append({"Commodity": name_of(cid), "Rule": C.COMMODITIES[cid]["roll"] or "not flagged",
                             "Flagged days": int(f.sum()), "Typical move on flagged days": None,
                             "Typical move on other days": float(r.abs().median()), "Ratio": None})
                continue
            rows.append({"Commodity": name_of(cid), "Rule": C.COMMODITIES[cid]["roll"], "Flagged days": int(f.sum()),
                         "Typical move on flagged days": float(r[f].abs().median()),
                         "Typical move on other days": float(r[~f].abs().median()),
                         "Ratio": float(r[f].abs().median() / r[~f].abs().median())})
        rt = pd.DataFrame(rows)
        st.caption("A check on the roll calendar. If the flagged days really are contract switches, the typical "
                   "absolute return on those days should be larger than on ordinary days (ratio above 1).")
        v = rt.copy()
        for c in ("Typical move on flagged days", "Typical move on other days"):
            v[c] = v[c].map(lambda z: fmt_pct(z, 2) if z is not None and not pd.isna(z) else "n/a")
        v["Ratio"] = v["Ratio"].map(lambda z: fmt_num(z, 2) if z is not None and not pd.isna(z) else "n/a")
        show_df(v, key="roll_tab")
        explain_btn("roll", "What is a futures roll and why mask it?")
        if "WTI_SPOT" in raw_ret.columns and "WTI" in raw_ret.columns:
            both = pd.concat([raw_ret["WTI"], raw_ret["WTI_SPOT"], flags["WTI"]], axis=1).dropna()
            both.columns = ["fut", "spot", "flag"]
            if len(both) > 200 and both["flag"].sum() > 10:
                gap = (both["fut"] - both["spot"]).abs()
                st.markdown(f"**Cross-check against the spot price.** WTI futures and the FRED spot price have a same-day return "
                            f"correlation of {both['fut'].corr(both['spot']):.2f}. The typical gap between the two returns is "
                            f"{fmt_pct(gap[both['flag'] == 1].median(), 2)} on flagged roll days and "
                            f"{fmt_pct(gap[both['flag'] == 0].median(), 2)} on other days.")
    rebuild_panel(stamp, meta)


# --------------------------------------------------------------------------
# Page: Pair explorer
# --------------------------------------------------------------------------
def page_pair(stamp, meta):
    ret = load_returns(stamp, True)
    comms = [c for c in C.COMMODITIES if c in ret.columns and ret[c].notna().sum() > 300]
    secs = [s for s in C.SECTORS if s in ret.columns and ret[s].notna().sum() > 300]
    sb = st.sidebar
    sb.markdown("### Pair")
    c = sb.selectbox("Commodity", comms, format_func=name_of, key="pair_c")
    s = sb.selectbox("Sector ETF", secs, format_func=sector_label, key="pair_s")
    freq = sb.radio("Frequency", list(C.FREQ), format_func=lambda k: C.FREQ[k]["label"], horizontal=True, key="pair_f")
    target = sb.radio("Sector return measured as", list(C.TARGETS), format_func=lambda k: C.TARGETS[k], key="pair_t")
    mask = sb.toggle("Mask futures roll days", value=True, key="pair_m")
    use_ctrl = sb.toggle("Control for market, dollar, VIX, rates", value=True, key="pair_ctl")
    f = C.FREQ[freq]
    unit = {"D": "day", "W": "week", "M": "month"}[freq]
    x, y, ctrl = pair_series(stamp, mask, freq, target, c, s)
    both = pd.concat([x, y], axis=1).dropna()
    page_title(f"{name_of(c)} → {sector_label(s)}")
    hyp = C.HYPOTHESES.get((c, s))
    if hyp:
        st.markdown(f"**Economic link ({hyp[0]}).** {hyp[1]}")
    else:
        st.markdown("**Economic link.** No specific link was hypothesised for this pair; it serves as a comparison case.")
    if len(both) < f["min_obs"]:
        st.warning(f"Only {len(both)} overlapping {unit}s of data for this pair at this frequency; at least {f['min_obs']} are needed.")
        return
    st.caption(f"{len(both):,} {unit}s from {both.index[0]:%b %Y} to {both.index[-1]:%b %Y}. Target: {C.TARGETS[target].lower()}. "
               f"Roll days {'masked' if mask else 'not masked'}.")
    args = (stamp, mask, freq, target, c, s)
    ccf = c_ccf(*args, f["ccf_lag"])
    g = c_granger(*args, f["max_lag"], use_ctrl, False)
    gr = c_granger(*args, f["max_lag"], use_ctrl, True)
    lr = c_lagreg(*args, f["reg_lags"], use_ctrl)
    tabs = st.tabs(["Summary", "1 Cross-correlation", "2 Granger causality", "3 Lagged regression",
                    "4 Rolling correlation", "Stability and regimes", "Events"])

    # ---- Summary
    with tabs[0]:
        corr0 = float(ccf.loc[ccf["lag"] == 0, "corr"].iloc[0])
        ll, lc, lp = S.best_lag(ccf, "lead")
        cols = st.columns(4)
        stat(cols[0], f"Same-{unit} correlation", fmt_num(corr0), "corr0", r2pct=fmt_pct(corr0 ** 2))
        stat(cols[1], "Strongest lead correlation", f"{fmt_num(lc)} at lag {ll}", "ccf_lead", lag=ll, p=fmt_p(lp), r2pct=fmt_pct(lc ** 2, 2))
        if g:
            stat(cols[2], "Granger test (robust p)", fmt_p(g["p_robust"]), "granger_robust", p=fmt_p(g["p_robust"]))
        if lr:
            stat(cols[3], "Total lagged effect", fmt_num(lr["sum_beta"], 4), "sum_beta",
                 pct_effect=f"{lr['sum_beta']:+.3f}%", lags=f["reg_lags"])
        rs = c_rollstats(*args, f["reg_lags"], f["roll_window"], f["roll_step"])
        wf = c_walk(*args, f["reg_lags"], use_ctrl)
        rolling_vote = None
        if len(rs) and lr:
            rolling_vote = float((np.sign(rs["sum_beta"]) == np.sign(lr["sum_beta"])).mean())
        rows = [
            {"Method": "1 Cross-correlation", "Says the commodity leads?": "Yes" if lp < 0.05 else "No",
             "Lag it points to": f"{ll} {unit}(s)", "Evidence": f"correlation {lc:+.3f}, adjusted p {fmt_p(lp)}"},
        ]
        if g:
            rows.append({"Method": "2 Granger causality", "Says the commodity leads?": "Yes" if g["p_robust"] < 0.05 else "No",
                         "Lag it points to": f"up to {g['lag']} {unit}(s)", "Evidence": f"robust p {fmt_p(g['p_robust'])}"})
        if lr:
            rows.append({"Method": "3 Lagged regression", "Says the commodity leads?": "Yes" if lr["p_joint"] < 0.05 else "No",
                         "Lag it points to": f"{lr['top_lag']} {unit}(s)",
                         "Evidence": f"total effect {lr['sum_beta']:+.4f}, joint p {fmt_p(lr['p_joint'])}"})
        if rolling_vote is not None:
            rows.append({"Method": "4 Rolling correlation / stability",
                         "Says the commodity leads?": "Yes" if rolling_vote >= 0.6 else "No",
                         "Lag it points to": "same lags as method 3",
                         "Evidence": f"same sign in {fmt_pct(rolling_vote, 0)} of rolling windows"})
        st.subheader("Do the four methods agree?")
        show_df(pd.DataFrame(rows), key="agree_tab")
        yes = sum(r["Says the commodity leads?"] == "Yes" for r in rows)
        rev_sig = bool(gr and gr["p_robust"] < 0.05)
        summ = load_table(stamp, "pair_summary")
        sel = summ[(summ["freq"] == freq) & (summ["target"] == target) & (summ["commodity"] == c) & (summ["sector"] == s)] if len(summ) else summ
        st.subheader("Plain-English reading")
        txt = [f"{yes} of {len(rows)} methods say {name_of(c)} moves before the {C.SECTORS[s]['name']} sector."]
        if lr and lr["p_joint"] < 0.05:
            txt.append(f"After a 1% rise in the commodity, the sector tends to move {lr['sum_beta']:+.3f}% in total over the next "
                       f"{f['reg_lags']} {unit}s, most of it at lag {lr['top_lag']}.")
        elif lr:
            txt.append(f"The delayed effect ({lr['sum_beta']:+.4f} in total) cannot be told apart from zero.")
        txt.append(f"The same-{unit} correlation is {corr0:+.2f}, so most of whatever the two share happens within the {unit}.")
        if rev_sig:
            txt.append("The reverse test is also significant: the sector's past helps predict the commodity. "
                       "The later stock-market close can produce this by itself.")
        if wf:
            txt.append(f"In forecasts that use only past data, adding the commodity "
                       f"{'lowered' if wf['oos_r2_vs_control'] > 0 else 'did not lower'} the error "
                       f"(out-of-sample R-squared {fmt_pct(wf['oos_r2_vs_control'], 2)}).")
        st.write(" ".join(txt))
        if len(sel):
            r = sel.iloc[0]
            st.markdown(f"**Scan verdict for these settings:** {pill(r['verdict'])} q-value across all pairs {fmt_p(r['gc_q'])}. "
                        f"Checks passed: false-discovery control {'yes' if r['check_fdr'] else 'no'}, "
                        f"stable sign {'yes' if r['check_stable'] else 'no'}, "
                        f"out-of-sample gain {'yes' if r['check_oos'] else 'no'}.", unsafe_allow_html=True)
            st.caption("The scan always uses roll masking and the lagged controls; it can differ from the numbers above if you switched those off.")
            explain_btn("verdict", "How is the verdict decided?")

    # ---- 1 CCF
    with tabs[1]:
        Ks = {"D": 10, "W": 8, "M": 6}[freq]
        lag_scrubber(x, y, name_of(c), s, unit, COMMODITY_COLORS.get(c, BLUE), K=Ks, win={"D": 90, "W": 60, "M": 48}[freq])
        st.caption("Drag the red dial (or use the arrow keys) to shift the sector against the commodity; drag the price chart or the strip "
                   "below it to move through history. The correlation uses the whole sample, not only the window on screen.")
        st.caption(f"Correlation between the commodity's return k {unit}s earlier and the sector's return now.")
        colors = [ORANGE if k < 0 else (GRAY if k == 0 else BLUE) for k in ccf["lag"]]
        fig = go.Figure()
        for nm, colr, sel_ in (("Sector moves first", ORANGE, ccf["lag"] < 0), ("Same period", GRAY, ccf["lag"] == 0),
                               ("Commodity moves first", BLUE, ccf["lag"] > 0)):
            d = ccf[sel_]
            fig.add_trace(go.Bar(x=d["lag"], y=d["corr"], name=nm, marker=dict(color=colr),
                                 customdata=np.column_stack([d["p"], d["n"]]),
                                 hovertemplate="lag %{x}<br>correlation %{y:.4f}<br>p-value %{customdata[0]:.4f}<br>n = %{customdata[1]:,.0f}<extra>" + nm + "</extra>"))
        band = float(ccf["band"].median())
        fig.add_hline(y=band, line=dict(color=MUTED, width=1, dash="dot"))
        fig.add_hline(y=-band, line=dict(color=MUTED, width=1, dash="dot"),
                      annotation_text="95% band", annotation_position="bottom right", annotation_font_color=MUTED)
        lead = ccf[ccf["lag"] != 0]["corr"].abs().max()
        zoom = st.toggle("Zoom in on the leads and lags (hide the height of the same-period bar)", value=abs(corr0) > 4 * lead, key="ccf_zoom")
        if zoom:
            lim = max(1.6 * lead, 2.2 * band)
            fig.update_yaxes(range=[-lim, lim])
        show_fig(style(fig, 400, xtitle=f"Lag in {unit}s (positive: commodity first)", ytitle="Correlation"), "ccf_fig")
        cols = st.columns(3)
        stat(cols[0], f"Same-{unit} correlation", fmt_num(corr0), "corr0", r2pct=fmt_pct(corr0 ** 2))
        stat(cols[1], "Strongest lead", f"{fmt_num(lc)} at lag {ll}", "ccf_lead", lag=ll, p=fmt_p(lp), r2pct=fmt_pct(lc ** 2, 2))
        fl, fc, fp = S.best_lag(ccf, "follow")
        with cols[2]:
            st.metric("Strongest when the sector moves first", f"{fmt_num(fc)} at lag {fl}")
            explain_btn("nonsync", "Why might the sector seem to lead?")
        cA, cB = st.columns(2)
        with cA:
            explain_btn("ccf", "What is a cross-correlation?")
        with cB:
            explain_btn("band", "What is the dotted band?")
        with st.expander("Table of values"):
            v = ccf.assign(corr=ccf["corr"].round(4), p=ccf["p"].map(fmt_p))[["lag", "corr", "p", "n"]]
            v.columns = ["Lag", "Correlation", "p-value", "Observations"]
            show_df(v, key="ccf_table")

    # ---- 2 Granger
    with tabs[2]:
        if not g:
            st.warning("Not enough data for the Granger test at these settings.")
        else:
            st.caption("Does the commodity's past improve the prediction of the sector beyond the sector's own past"
                       + (" and yesterday's market, dollar, VIX and rate moves?" if use_ctrl else "?"))
            cols = st.columns(4)
            stat(cols[0], "Commodity → sector, robust p", fmt_p(g["p_robust"]), "granger_robust", p=fmt_p(g["p_robust"]))
            stat(cols[1], "Classical F-test p", fmt_p(g["p"]), "granger", p=fmt_p(g["p"]), pct=chance_words(g["p"]))
            stat(cols[2], "Lags chosen by BIC", f"{g['lag']}", "bic", lag=g["lag"])
            if gr:
                stat(cols[3], "Sector → commodity, robust p", fmt_p(gr["p_robust"]), "reverse", p=fmt_p(gr["p_robust"]))
            verdict = ("adds predictive information" if g["p_robust"] < 0.05 else "does not add detectable predictive information")
            st.markdown(f"**Reading.** At the 5% level the commodity's past **{verdict}** about the sector's next {unit}. "
                        f"If there were truly no link, evidence this strong would appear {chance_words(g['p_robust'])}.")
            lags_ = list(range(1, g["lag"] + 1))
            fig = go.Figure(go.Bar(x=lags_, y=g["t"], marker=dict(color=BLUE), name="t-statistic",
                                   customdata=g["coef"], hovertemplate="lag %{x}<br>t = %{y:.2f}<br>coefficient %{customdata:.4f}<extra></extra>"))
            fig.add_hline(y=1.96, line=dict(color=MUTED, width=1, dash="dot"))
            fig.add_hline(y=-1.96, line=dict(color=MUTED, width=1, dash="dot"), annotation_text="±1.96",
                          annotation_position="bottom right", annotation_font_color=MUTED)
            fig.update_xaxes(dtick=1)
            show_fig(style(fig, 300, title="Commodity lag coefficients in the test regression (robust t-statistics)",
                           xtitle=f"Lag ({unit}s)", ytitle="t-statistic", legend=False), "gc_fig")
            if len(g["bic"]):
                with st.expander("How the lag length was chosen"):
                    b = g["bic"]
                    fig = go.Figure(go.Scatter(x=b["lag"], y=b["bic"] - b["bic"].min(), mode="lines+markers",
                                               line=dict(color=BLUE, width=2), marker=dict(size=8),
                                               hovertemplate="%{x} lag(s)<br>BIC above the minimum: %{y:.1f}<extra></extra>"))
                    fig.update_xaxes(dtick=1)
                    show_fig(style(fig, 260, xtitle="Number of lags", ytitle="BIC minus its minimum", legend=False), "bic_fig")
                    explain_body("bic", lag=g["lag"])
            explain_btn("granger", "What does 'Granger causality' mean?", p=fmt_p(g["p"]), pct=chance_words(g["p"]))

    # ---- 3 Lagged regression
    with tabs[3]:
        if not lr:
            st.warning("Not enough data for the lagged regression at these settings.")
        else:
            K = st.slider(f"Number of commodity lags ({unit}s)", 1, f["max_lag"], f["reg_lags"], key="lr_k")
            lrk = c_lagreg(*args, K, use_ctrl) or lr
            xt = lrk["xtable"]
            fig = go.Figure(go.Bar(x=xt["lag"], y=xt["coef"], marker=dict(color=BLUE),
                                   error_y=dict(type="data", array=1.96 * xt["se"], color=MUTED, thickness=1.2, width=3),
                                   customdata=np.column_stack([xt["t"], xt["p"]]),
                                   hovertemplate="lag %{x}<br>coefficient %{y:.4f}<br>t = %{customdata[0]:.2f}<br>p = %{customdata[1]:.4f}<extra></extra>"))
            fig.update_xaxes(dtick=1)
            show_fig(style(fig, 340, title="Sector response to a 1-unit commodity return, by lag (bars: 95% confidence interval)",
                           xtitle=f"Lag ({unit}s)", ytitle="Coefficient", legend=False), "lr_fig")
            cols = st.columns(4)
            stat(cols[0], "Total lagged effect", fmt_num(lrk["sum_beta"], 4), "sum_beta",
                 pct_effect=f"{lrk['sum_beta']:+.3f}%", lags=K)
            stat(cols[1], "Joint p-value", fmt_p(lrk["p_joint"]), "joint_p", p=fmt_p(lrk["p_joint"]))
            stat(cols[2], "Incremental R-squared", fmt_pct(lrk["incr_r2"], 2), "r2")
            stat(cols[3], "Strongest lag", f"{lrk['top_lag']} (t = {lrk['top_t']:.2f})", "lagreg")
            with st.expander("Full coefficient table"):
                v = lrk["table"].copy()
                v["term"] = v["term"].str.replace("x_l", "commodity lag ").str.replace("y_l", "sector lag ").str.replace("_l1", " (lag 1)").str.replace("const", "intercept")
                v["p"] = v["p"].map(fmt_p)
                v = v.round(dict(coef=5, se=5, t=2))
                v.columns = ["Term", "Coefficient", "Std. error", "t", "p-value"]
                show_df(v, key="lr_table")
                explain_btn("hac", "How are the standard errors computed?")
            st.subheader("Baseline forecast (out of sample)")
            wfk = c_walk(*args, K, use_ctrl)
            if not wfk:
                st.info("Not enough history for an out-of-sample test at this frequency.")
            else:
                st.caption(f"The model is re-estimated every {f['refit']} {unit}(s) using only earlier data, starting after the first "
                           f"{f['min_train']} {unit}s. {wfk['n_oos']:,} forecasts in total.")
                cols = st.columns(4)
                stat(cols[0], "Out-of-sample R² vs control model", fmt_pct(wfk["oos_r2_vs_control"], 2), "oos_r2")
                stat(cols[1], "Clark-West p-value", fmt_p(wfk["cw_p"]), "clark_west", p=fmt_p(wfk["cw_p"]))
                stat(cols[2], "Direction right", fmt_pct(wfk["hit_full"]), "hit_rate", control=fmt_pct(wfk["hit_control"]))
                with cols[3]:
                    st.metric("Out-of-sample R² vs historical mean", fmt_pct(wfk["oos_r2_vs_mean"], 2))
                ser = wfk["series"]
                fig = go.Figure(go.Scatter(x=ser.index, y=ser["cum_gain"], mode="lines", line=dict(color=BLUE, width=2),
                                           hovertemplate="%{x|%b %Y}<br>cumulative gain %{y:.5f}<extra></extra>"))
                show_fig(style(fig, 300, title="Cumulative forecast gain from adding the commodity (rising: helping, falling: hurting)",
                               ytitle="Cumulative squared-error reduction", legend=False), "wf_fig")
                st.markdown(f"**Reading.** Over the whole test period, adding the commodity "
                            f"{'reduced' if wfk['oos_r2_vs_control'] > 0 else 'increased'} squared forecast error by "
                            f"{abs(100 * wfk['oos_r2_vs_control']):.2f}% relative to the control model. Stretches where the line falls are periods "
                            "when the relationship estimated from the past stopped working.")

    # ---- 4 Rolling
    with tabs[4]:
        cA, cB = st.columns(2)
        window = cA.select_slider(f"Window ({unit}s)", options=sorted({f["roll_window"] // 2, f["roll_window"], f["roll_window"] * 2}),
                                  value=f["roll_window"], key="roll_w")
        default_lag = int(lr["top_lag"]) if lr else 1
        lag_k = cB.slider(f"Lead lag to track ({unit}s)", 1, f["max_lag"], min(default_lag, f["max_lag"]), key="roll_lag")
        r0 = S.rolling_correlation(x, y, window, 0).dropna()
        rk = S.rolling_correlation(x, y, window, lag_k).dropna()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=r0.index, y=r0, name=f"Same {unit}", mode="lines", line=dict(color=GRAY, width=2),
                                 hovertemplate="%{x|%b %Y}<br>%{y:.3f}<extra>same " + unit + "</extra>"))
        fig.add_trace(go.Scatter(x=rk.index, y=rk, name=f"Commodity {lag_k} {unit}(s) earlier", mode="lines", line=dict(color=BLUE, width=2),
                                 hovertemplate="%{x|%b %Y}<br>%{y:.3f}<extra>lag " + str(lag_k) + "</extra>"))
        b = 1.96 / math.sqrt(window)
        fig.add_hline(y=b, line=dict(color=MUTED, width=1, dash="dot"))
        fig.add_hline(y=-b, line=dict(color=MUTED, width=1, dash="dot"), annotation_text="95% band for one window",
                      annotation_position="bottom right", annotation_font_color=MUTED)
        show_fig(style(fig, 400, ytitle="Rolling correlation"), "roll_fig")
        if len(rk):
            full_sign = np.sign(rk.mean())
            cols = st.columns(3)
            cols[0].metric("Average lead correlation", fmt_num(float(rk.mean())))
            cols[1].metric("Share of time on the same side of zero", fmt_pct(float((np.sign(rk) == full_sign).mean()), 0))
            cols[2].metric("Share of time outside the band", fmt_pct(float((rk.abs() > b).mean()), 0))
        explain_btn("rolling", "How do I read a rolling correlation?")

    # ---- Stability & regimes
    with tabs[5]:
        st.subheader("Is the lagged effect stable over time?")
        rs = c_rollstats(*args, f["reg_lags"], f["roll_window"], f["roll_step"])
        if len(rs) and lr:
            sig = rs["p_joint"] < 0.05
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=rs["end"], y=rs["sum_beta"], mode="lines", line=dict(color=BLUE, width=2), name="Total lagged effect",
                                     hovertemplate="window ending %{x|%b %Y}<br>total effect %{y:.4f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=rs.loc[sig, "end"], y=rs.loc[sig, "sum_beta"], mode="markers", name="Window significant at 5%",
                                     marker=dict(color=ORANGE, size=8, line=dict(color="#0d1117", width=2)),
                                     hovertemplate="window ending %{x|%b %Y}<br>total effect %{y:.4f}<extra>significant</extra>"))
            fig.add_hline(y=lr["sum_beta"], line=dict(color=MUTED, width=1, dash="dash"), annotation_text="full sample",
                          annotation_font_color=MUTED)
            show_fig(style(fig, 360, title=f"Total lagged effect re-estimated in rolling {f['roll_window']}-{unit} windows",
                           ytitle="Sum of lag coefficients"), "stab_fig")
            same = float((np.sign(rs["sum_beta"]) == np.sign(lr["sum_beta"])).mean())
            cols = st.columns(3)
            stat(cols[0], "Windows with the full-sample sign", fmt_pct(same, 0), "stability")
            stat(cols[1], "Windows significant on their own", fmt_pct(float(sig.mean()), 0), "sig_share")
            cols[2].metric("Windows", f"{len(rs)}")
        sp = c_subperiods(*args, f["reg_lags"])
        if len(sp):
            fig = go.Figure(go.Bar(x=sp["period"], y=sp["sum_beta"], marker=dict(color=BLUE),
                                   error_y=dict(type="data", array=1.96 * sp["sum_se"], color=MUTED, thickness=1.2, width=3),
                                   customdata=np.column_stack([sp["p_joint"], sp["n"], sp["corr_lag0"]]),
                                   hovertemplate="%{x}<br>total effect %{y:.4f}<br>joint p %{customdata[0]:.3f}<br>n = %{customdata[1]:,.0f}<br>same-period corr %{customdata[2]:.2f}<extra></extra>"))
            show_fig(style(fig, 300, title="Total lagged effect by calendar block (bars: 95% confidence interval)",
                           ytitle="Sum of lag coefficients", legend=False), "sub_fig")
        st.subheader("Does it depend on market conditions?")
        if freq != "D":
            st.info("Regime analysis uses daily data, whatever frequency is selected in the sidebar.")
        reg_all = R.build_regimes(load_prices(stamp), c)
        rname = st.selectbox("Split the sample by", list(reg_all.columns), key="reg_name")
        tab, pdiff = c_regimes(stamp, mask, target, c, s, C.FREQ["D"]["reg_lags"], rname)
        if len(tab) == 0:
            st.info("Not enough data in each regime.")
        else:
            fig = go.Figure(go.Bar(x=tab["regime"], y=tab["sum_beta"], marker=dict(color=BLUE),
                                   error_y=dict(type="data", array=1.96 * tab["sum_se"], color=MUTED, thickness=1.2, width=3),
                                   customdata=np.column_stack([tab["p_joint"], tab["n"]]),
                                   hovertemplate="%{x}<br>total lagged effect %{y:.4f}<br>joint p %{customdata[0]:.3f}<br>%{customdata[1]:,.0f} days<extra></extra>"))
            show_fig(style(fig, 300, title="Total lagged effect inside each regime (daily; bars: 95% confidence interval)",
                           ytitle="Sum of lag coefficients", legend=False), "reg_fig")
            v = pd.DataFrame({"Regime": tab["regime"], "Days": tab["n"], "Share of sample": tab["share"].map(lambda z: fmt_pct(z, 0)),
                              "Same-day correlation": tab["corr_same_day"].round(3), "Lag-1 correlation": tab["corr_lag1"].round(3),
                              "Total lagged effect": tab["sum_beta"].round(4), "Joint p-value": tab["p_joint"].map(fmt_p)})
            show_df(v, key="reg_tab")
            if not np.isnan(pdiff):
                st.markdown(f"**Do the regimes differ?** Test of equal lag coefficients across regimes: p = {fmt_p(pdiff)}. "
                            + ("The lagged relationship is different across these conditions." if pdiff < 0.05
                               else "No reliable difference: the lagged relationship looks the same across these conditions."))
            explain_btn("regime", "How are regimes defined?")

    # ---- Events
    with tabs[6]:
        evs = E.events_for(c)
        if not evs:
            st.info(f"No scheduled-report calendar is defined for {name_of(c).lower()}. Calendars exist for crude oil, gasoline, natural gas and grains.")
        else:
            ev = st.selectbox("Scheduled catalyst", evs, format_func=lambda k: E.EVENT_TYPES[k]["name"], key="ev_pick")
            lp_, es = c_events(stamp, mask, target, c, s, ev)
            st.caption("Daily data. The question: when the commodity moves on a report day, does the sector finish reacting the same day, "
                       "or does part of the reaction arrive on later days?")
            cols = st.columns(3)
            cols[0].metric("Event days in the sample", f"{es['n_events']:,}")
            cols[1].metric("Typical commodity move on event days", fmt_pct(es["abs_event"], 2))
            cols[2].metric("Typical move on other days", fmt_pct(es["abs_normal"], 2))
            if len(lp_) == 0:
                st.warning("Too few event days overlap this pair's history to estimate a response. "
                           "Add dates to the CSV files in the events folder to extend coverage.")
            else:
                d = lp_[lp_["kind"] == "day"]
                fig = go.Figure()
                fig.add_trace(go.Bar(x=d["h"], y=d["b_normal"], name="Ordinary days", marker=dict(color=GRAY),
                                     error_y=dict(type="data", array=1.96 * d["se_normal"], color=MUTED, thickness=1.2, width=3),
                                     hovertemplate="day +%{x}<br>response %{y:.4f}<extra>ordinary days</extra>"))
                fig.add_trace(go.Bar(x=d["h"], y=d["b_event"], name="Event days", marker=dict(color=BLUE),
                                     error_y=dict(type="data", array=1.96 * d["se_event"], color=MUTED, thickness=1.2, width=3),
                                     hovertemplate="day +%{x}<br>response %{y:.4f}<extra>event days</extra>"))
                fig.update_xaxes(dtick=1)
                fig.update_layout(barmode="group", bargroupgap=0.08)
                show_fig(style(fig, 360, title="Sector response to a commodity move, by days since the move",
                               xtitle="Trading days after the commodity move (0 = same day)", ytitle="Response per unit of commodity return"), "ev_fig")
                dr = lp_[(lp_["kind"] == "drift") & (lp_["h"] == lp_["h"].max())]
                d0 = d[d["h"] == 0]
                if len(dr) and len(d0):
                    dr, d0 = dr.iloc[0], d0.iloc[0]
                    z = dr["b_event"] / dr["se_event"] if dr["se_event"] > 0 else np.nan
                    delayed = abs(z) > 1.96
                    st.markdown(
                        f"**Reading.** On event days the same-day response is {d0['b_event']:+.3f} per unit of commodity return "
                        f"(ordinary days: {d0['b_normal']:+.3f}). Over the following {int(dr['h'])} days the sector moves a further "
                        f"{dr['b_event']:+.3f} (z = {z:.2f}). "
                        + ("That later movement is statistically distinguishable from zero: part of the reaction is delayed."
                           if delayed else "That later movement is not distinguishable from zero: the reaction is essentially complete on the day."))
                src = E.EVENT_TYPES[ev]["source"]
                st.caption("Event dates: " + ("rule-based approximation of the weekly release schedule." if src == "rule"
                                              else f"read from events/{src}; coverage is limited to the dates listed there."))
                explain_btn("local_projection", "How is the event response measured?")


# --------------------------------------------------------------------------
# Page: Scan and findings
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def c_scan_ccf(stamp, freq, target, K):
    rd = agg_returns(stamp, True, freq)
    out = {}
    for c in C.COMMODITIES:
        for s in C.SECTORS:
            if c not in rd.columns or s not in rd.columns:
                continue
            y = P.target_series(rd, s, target)
            try:
                cc = S.cross_correlation(rd[c], y, K)
            except Exception:
                continue
            if len(cc) != 2 * K + 1 or cc["corr"].isna().all():
                continue
            out[(c, s)] = ([round(float(v), 5) if pd.notna(v) else 0.0 for v in cc["corr"]], float(cc["band"].median()))
    return out


def page_scan(stamp, meta):
    page_title("Scan and findings", "All 110 pairs at once, corrected for testing so many.")
    summ = load_table(stamp, "pair_summary")
    if not len(summ):
        st.warning("The scan has not been run yet. Use the rebuild panel at the bottom of Data and cleaning.")
        return
    headline_table(stamp)
    cA, cB, cC = st.columns(3)
    freq = cA.radio("Frequency", list(C.FREQ), format_func=lambda k: C.FREQ[k]["label"], horizontal=True, key="scan_f")
    target = cB.radio("Sector return measured as", list(C.TARGETS), format_func=lambda k: C.TARGETS[k], key="scan_t")
    metric = cC.selectbox("Colour the grid by", ["Total lagged effect (t-statistic)", "Same-period correlation",
                                                  "Granger evidence after correction (-log10 q)"], key="scan_m")
    d = summ[(summ["freq"] == freq) & (summ["target"] == target)].copy()
    unit = {"D": "day", "W": "week", "M": "month"}[freq]
    comms = [c for c in C.COMMODITIES if c in set(d["commodity"])]
    secs = [s for s in C.SECTORS if s in set(d["sector"])]
    if metric.startswith("Total"):
        col, scale, zmid, fmt = "lr_sum_t", DIVERGING, 0, ".1f"
    elif metric.startswith("Same"):
        col, scale, zmid, fmt = "corr0", DIVERGING, 0, ".2f"
    else:
        d["mlq"] = -np.log10(d["gc_q"].clip(lower=1e-12))
        col, scale, zmid, fmt = "mlq", SEQUENTIAL, None, ".1f"
    z = d.pivot(index="commodity", columns="sector", values=col).reindex(index=comms, columns=secs)
    verd = d.pivot(index="commodity", columns="sector", values="verdict").reindex(index=comms, columns=secs)
    qv = d.pivot(index="commodity", columns="sector", values="gc_q").reindex(index=comms, columns=secs)
    lagv = d.pivot(index="commodity", columns="sector", values="lr_top_lag").reindex(index=comms, columns=secs)
    mark = verd.replace({"Strong": "●", "Moderate": "◐", "Fragile": "○", "No evidence": ""}).fillna("")
    text = z.round(2).astype(str).where(z.notna(), "") + " " + mark
    lim = float(np.nanmax(np.abs(z.to_numpy()))) if zmid == 0 else float(np.nanmax(z.to_numpy()))
    Kl = {"D": 10, "W": 8, "M": 6}[freq]
    ccfs = c_scan_ccf(stamp, freq, target, Kl)
    hyp = d.pivot(index="commodity", columns="sector", values="hypothesis").reindex(index=comms, columns=secs)
    c0 = d.pivot(index="commodity", columns="sector", values="corr0").reindex(index=comms, columns=secs)
    cells = []
    for i, cm in enumerate(comms):
        for j, sc in enumerate(secs):
            zv = z.loc[cm, sc]
            cc = ccfs.get((cm, sc))
            cells.append(dict(i=i, j=j, z=None if pd.isna(zv) else float(zv), txt="" if pd.isna(zv) else format(float(zv), fmt),
                              mark=verd.loc[cm, sc] if verd.loc[cm, sc] in ("Strong", "Moderate", "Fragile") else None,
                              verdict=None if pd.isna(verd.loc[cm, sc]) else str(verd.loc[cm, sc]),
                              q=None if pd.isna(qv.loc[cm, sc]) else float(qv.loc[cm, sc]),
                              lag=None if pd.isna(lagv.loc[cm, sc]) else int(lagv.loc[cm, sc]),
                              corr0=None if pd.isna(c0.loc[cm, sc]) else float(c0.loc[cm, sc]),
                              hyp=str(hyp.loc[cm, sc]).replace("none", "not hypothesised") if not pd.isna(hyp.loc[cm, sc]) else "",
                              ccf=cc[0] if cc else None, band=cc[1] if cc else 0.03))
    heat_lens([dict(label=(lambda n_: n_[0].upper() + n_[1:])(name_of(cm).replace(" crude oil", "").replace("RBOB ", "")), color=COMMODITY_COLORS.get(cm, INK)) for cm in comms],
              secs, cells, metric, scale, None if zmid is None else 0, lim, unit, Kl, [COMMODITY_COLORS.get(cm, INK) for cm in comms])
    st.caption("Rows are commodities, columns are sector ETFs. Marks: ● strong, ○ moderate or fragile evidence that the commodity leads. "
               "Empty cells have too little overlapping history.")
    n = len(d)
    raw5 = int((d["gc_p_robust"] < 0.05).sum())
    fdr = int((d["gc_q"] < 0.10).sum())
    bonf = int((d["gc_bonf"] < 0.05).sum())
    cols = st.columns(4)
    cols[0].metric("Pairs tested", n)
    with cols[1]:
        st.metric("Pass at 5% before correction", raw5, delta=f"{0.05 * n:.1f} expected by luck", delta_color="off")
        explain_btn("pvalue")
    stat(cols[2], "Survive false-discovery control", f"{fdr}", "fdr")
    stat(cols[3], "Survive Bonferroni", f"{bonf}", "bonferroni")

    st.subheader("Shortlist: pairs worth modeling")
    keep = d[d["gc_q"] < 0.10].sort_values(["checks_passed", "gc_q"], ascending=[False, True])
    if not len(keep):
        st.info(f"No pair survives false-discovery control at the {C.FREQ[freq]['label'].lower()} frequency for this target. "
                "On this evidence, none of the delayed relationships is reliable enough to model.")
    else:
        v = pd.DataFrame({
            "Commodity": keep["commodity"].map(name_of), "Sector": keep["sector"], "Verdict": keep["verdict"],
            "Economic link": keep["hypothesis"].replace("none", "not hypothesised"),
            f"Lag ({unit}s)": keep["lr_top_lag"].astype("Int64"), "Total lagged effect": keep["lr_sum_beta"].round(4),
            "Granger q": keep["gc_q"].map(fmt_p), "Same sign in rolling windows": keep["roll_same_sign"].map(lambda z: fmt_pct(z, 0)),
            "Out-of-sample R²": keep["oos_r2_vs_control"].map(lambda z: fmt_pct(z, 2)),
            f"Same-{unit} correlation": keep["corr0"].round(2), "Sample": keep["start"].str[:4] + "-" + keep["end"].str[:4]})
        show_df(v, key="short_tab")
        explain_btn("verdict", "How is the verdict decided?")
    st.subheader("What the scan says about the hypotheses")
    d["link"] = d["hypothesis"].replace({"none": "Not hypothesised", "direct": "Direct link", "indirect": "Indirect link"})
    g = d.groupby("link").agg(pairs=("gc_q", "size"), lead=("gc_q", lambda q: int((q < 0.10).sum())),
                              rev=("rev_q", lambda q: int((q < 0.10).sum())),
                              corr=("corr0", lambda v: float(v.abs().mean()))).reset_index()
    g.columns = ["Type of economic link", "Pairs", "Commodity leads (q < 0.10)", "Sector leads (q < 0.10)", f"Average |same-{unit} correlation|"]
    g[f"Average |same-{unit} correlation|"] = g[f"Average |same-{unit} correlation|"].round(3)
    show_df(g, key="hyp_tab")
    rev_n = int((d["rev_q"] < 0.10).sum())
    st.markdown(f"**Reading.** {fdr} of {n} pairs show the commodity leading after correction, and {rev_n} show the sector leading. "
                f"Same-{unit} co-movement is far larger than any delayed effect: the typical absolute same-{unit} correlation is "
                f"{d['corr0'].abs().mean():.2f}, while the typical strongest lead correlation is {d['ccf_lead_corr'].abs().mean():.3f}.")
    explain_btn("nonsync", "Why would the sector appear to lead?")
    with st.expander("Full results table and download"):
        show_df(d.drop(columns=["link"], errors="ignore").round(5), key="full_tab", height=420)
        st.download_button("Download all scan results (CSV)", summ.to_csv(index=False).encode(), "pair_summary.csv", "text/csv")
    robustness_section(stamp)


def robustness_section(stamp):
    rs = load_table(stamp, "robust_summary")
    rp = load_table(stamp, "robust_pairs")
    op = load_table(stamp, "opec_robust")
    st.subheader("Robustness: does the answer survive different choices?")
    if not len(rs):
        st.info("The robustness checks have not been run yet. Run `python -m leadlag.robustness` in the project folder.")
        return
    st.caption("Every pair re-tested under nine settings. Each cell: pairs where the commodity leads after false-discovery "
               "control (q < 0.10), with the number significant at 5% before correction in brackets.")
    cols = [(f, t) for f in C.FREQ for t in C.TARGETS]
    names = {(f, t): f"{C.FREQ[f]['label']}, {'raw' if t == 'raw' else 'vs S&P'}" for f, t in cols}
    rows = []
    for v in rs["variant"].unique():
        d = rs[rs["variant"] == v]
        row = {"Setting": d["label"].iloc[0]}
        for f, t in cols:
            r = d[(d["freq"] == f) & (d["target"] == t)]
            row[names[(f, t)]] = f"{int(r['fdr'].iloc[0])} ({int(r['raw5'].iloc[0])} of {int(r['pairs'].iloc[0])})" if len(r) else "n/a"
        dx = d[(d["freq"] == "D") & (d["target"] == "excess")]
        row["Daily: sector leads (vs S&P)"] = int(dx["rev_fdr"].iloc[0]) if len(dx) else None
        rows.append(row)
    show_df(pd.DataFrame(rows), key="rob_tab")
    base = rs[rs["variant"] == "baseline"]
    others = rs[rs["variant"] != "baseline"]
    dw = others[others["freq"].isin(["D", "W"])].groupby("variant")["fdr"].sum()
    clean = int((dw == 0).sum())
    most = 0
    if len(rp):
        dwp = rp[(rp["q"] < 0.10) & rp["freq"].isin(["D", "W"])].groupby(["freq", "target", "commodity", "sector"]).size()
        most = int(dwp.max()) if len(dwp) else 0
    st.markdown(f"**Reading.** At the daily and weekly frequencies no commodity lead survives correction in the baseline, nor in "
                f"{clean} of the {len(dw)} alternative settings. Where a few do appear, they change from setting to setting: no daily "
                f"or weekly pair survives in more than {most} of the {rs['variant'].nunique()} settings. Most appear when the lagged "
                "market, dollar, VIX and rate controls are dropped, which is why the scan keeps them. The sector-leads-commodity "
                "pattern holds in most full-sample settings but is concentrated in 2008-2019 and nearly absent before 2008 and "
                "after 2020, consistent with a closing-time effect rather than real information flow.")
    if len(rp):
        sv = rp[rp["q"] < 0.10].groupby(["freq", "target", "commodity", "sector"])["variant"].apply(list).reset_index()
        sv["n"] = sv["variant"].map(len)
        sv = sv[sv["n"] >= 2].sort_values("n", ascending=False)
        if len(sv):
            lab = dict(zip(rs["variant"], rs["label"]))
            v = pd.DataFrame({"Pair": [f"{name_of(r.commodity)} → {r.sector}" for r in sv.itertuples()],
                              "Frequency": sv["freq"].map(lambda k: C.FREQ[k]["label"]),
                              "Sector return": sv["target"].map(lambda k: "raw" if k == "raw" else "vs S&P"),
                              "Settings where it survives": sv["n"].map(lambda n: f"{n} of {rs['variant'].nunique()}"),
                              "Which": sv["variant"].map(lambda l: ", ".join(lab.get(x, x) for x in l))})
            st.markdown("**Pairs that survive in more than one setting**")
            show_df(v, key="rob_pairs")
    explain_btn("robustness", "Why test so many settings?")
    if len(op):
        st.markdown("**The OPEC event result**")
        sub = op[op["kind"] == "subset"]
        v = pd.DataFrame({"Event days": sub["label"], "Sector return": sub["target"].map(lambda k: "raw" if k == "raw" else "vs S&P"),
                          "Events": sub["n_events"].astype(int), "Same-day response": sub["same_day"].round(3),
                          "Delayed drift, days 1-5": sub["drift"].round(3), "z": sub["z"].round(2),
                          "Ordinary days drift": sub["drift_normal"].round(3)})
        show_df(v, key="opec_rob")
        pl = op[op["kind"] == "placebo"]
        pz = load_table(stamp, "opec_placebo")
        if len(pl) and len(pz):
            r = pl.iloc[0]
            fig = go.Figure(go.Histogram(x=pz["drift"], nbinsx=60, marker=dict(color=GRAY), name="Random days",
                                         hovertemplate="drift %{x:.2f}<br>%{y} draws<extra></extra>"))
            fig.add_vline(x=float(r["obs_drift"]), line=dict(color=ORANGE, width=2),
                          annotation_text=f"OPEC days {r['obs_drift']:+.2f}", annotation_font_color=ORANGE)
            show_fig(style(fig, 300, title=f"Placebo test: delayed drift on {r['label']}",
                           xtitle="XLE delayed drift (days 1-5) per unit of WTI move", ytitle="Draws", legend=False), "opec_placebo_fig")
            ex = sub[(sub["key"] == "ex2020") & (sub["target"] == "raw")]
            ex_txt = f" Without 2020 the drift is {float(ex['drift'].iloc[0]):+.2f} (z = {float(ex['z'].iloc[0]):.2f})." if len(ex) else ""
            st.markdown(f"**Reading.** On all OPEC decision days the sector keeps moving with oil after the decision "
                        f"(drift {r['obs_drift']:+.2f}, z = {r['obs_z']:.2f}), but random sets of the same number of days produce a drift "
                        f"at least this large {100 * r['p_placebo_drift']:.1f}% of the time.{ex_txt} The apparent delay comes from the "
                        "March-April 2020 crash, so it is not a reliable pattern.")
        explain_btn("placebo", "What is a placebo test?")


# --------------------------------------------------------------------------
# Page: Method validation
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def c_experiment(stamp, c, s, lag, strength, seed):
    ret = load_returns(stamp, True)
    pair = pd.concat([ret[c], ret[s]], axis=1).dropna()
    rng = np.random.default_rng(seed)
    xs, ys = SY.make_synthetic(pair.iloc[:, 0].to_numpy(), pair.iloc[:, 1].to_numpy(), lag, strength, rng)
    det = SY.detect_all(xs, ys, 10, 252)
    ccf = S.cross_correlation(pd.Series(xs), pd.Series(ys), 12)
    return det, ccf, len(pair)


def page_validation(stamp, meta):
    page_title("Method validation", "Plant a lag of known length, then see which method finds it.")
    st.write("Before trusting a method on real markets, test it where the truth is known. A lead-lag relationship of a chosen "
             "length and strength is planted in otherwise unrelated real return series, and each method is asked to find it.")
    explain_btn("synthetic", "How is the artificial data made?")
    mc = load_table(stamp, "synthetic_mc")
    t1, t2 = st.tabs(["Monte Carlo study", "Run one experiment"])
    with t1:
        if not len(mc):
            st.warning("The validation study has not been run yet.")
        else:
            st.caption(f"Base series: {name_of(mc['base_commodity'].iloc[0])} and {mc['base_sector'].iloc[0]}, "
                       f"{int(mc['n_obs'].iloc[0]):,} days, {int(mc['n_sims'].iloc[0])} simulations per point, 5% significance level.")
            null = mc[mc["strength"] == 0].groupby("method")["detect_rate"].mean().reindex(SY.METHODS)
            cols = st.columns(4)
            for i, m in enumerate(SY.METHODS):
                cols[i].metric(f"False alarms: {m}", fmt_pct(float(null[m]), 1))
            cA, cB = st.columns([1, 5])
            with cA:
                explain_btn("power", "What should these be?")
            what = st.radio("Show", ["Detection rate (power)", "Named the correct lag", "Detected and named the correct lag"],
                            horizontal=True, key="mc_what")
            col = {"Detection rate (power)": "detect_rate", "Named the correct lag": "lag_accuracy",
                   "Detected and named the correct lag": "correct_rate"}[what]
            lags = sorted(mc["true_lag"].unique())
            st.markdown(" &nbsp; ".join(
                f'<span style="display:inline-block;width:11px;height:11px;border-radius:2px;background:{SERIES[i]};margin-right:5px"></span>'
                f'<span style="font-size:0.88rem">{m}</span>' for i, m in enumerate(SY.METHODS)), unsafe_allow_html=True)
            pcols = st.columns(len(lags))
            for j, L in enumerate(lags):
                sub = mc[(mc["true_lag"] == L) & ((mc["strength"] > 0) | (col == "detect_rate"))]
                fig = go.Figure()
                for i, m in enumerate(SY.METHODS):
                    q = sub[sub["method"] == m].sort_values("strength")
                    fig.add_trace(go.Scatter(x=q["strength"], y=q[col], name=m, mode="lines+markers",
                                             line=dict(color=SERIES[i], width=2), marker=dict(size=8, symbol=["circle", "square", "diamond", "triangle-up"][i]),
                                             showlegend=False,
                                             hovertemplate="strength %{x}<br>%{y:.0%}<extra>" + m + "</extra>"))
                if col == "detect_rate":
                    fig.add_hline(y=0.05, line=dict(color=MUTED, width=1, dash="dot"))
                fig.update_yaxes(range=[-0.03, 1.05], tickformat=".0%")
                with pcols[j]:
                    show_fig(style(fig, 360, title=f"Planted lag: {L} day(s)", xtitle="Planted strength", ytitle=what if j == 0 else None, legend=False), f"mc_{L}")
            st.caption("Strength is the planted term's size relative to the sector's own daily variability, so 0.05 corresponds to a "
                       "lead correlation of about 0.05. The dotted line marks the 5% false-alarm target.")
            p = mc[mc["strength"] > 0].groupby("method")[["detect_rate", "lag_accuracy"]].mean().reindex(SY.METHODS)
            best, worst = p["detect_rate"].idxmax(), p["detect_rate"].idxmin()
            long = mc[(mc["strength"] > 0) & (mc["true_lag"] == max(lags))].groupby("method")["detect_rate"].mean().reindex(SY.METHODS)
            st.markdown(f"**Reading.** Averaged over all planted cases, {best} detects the relationship most often "
                        f"({fmt_pct(float(p.loc[best, 'detect_rate']), 0)}) and {worst} least often "
                        f"({fmt_pct(float(p.loc[worst, 'detect_rate']), 0)}). At the longest planted lag ({max(lags)} days), "
                        f"{long.idxmin()} finds it only {fmt_pct(float(long.min()), 0)} of the time: a method that chooses "
                        "its own lag length can stop short of a relationship that sits at a longer lag.")
            with st.expander("Table of results"):
                v = mc[["true_lag", "strength", "method", "detect_rate", "lag_accuracy", "correct_rate"]].copy()
                v.columns = ["Planted lag", "Strength", "Method", "Detection rate", "Named correct lag", "Detected and correct"]
                show_df(v, key="mc_tab", height=380)
    with t2:
        ret = load_returns(stamp, True)
        comms = [c for c in C.COMMODITIES if c in ret.columns and ret[c].notna().sum() > 1500]
        secs = [s for s in C.SECTORS if s in ret.columns and ret[s].notna().sum() > 1500]
        a, b, c_, d_, e_ = st.columns(5)
        cx = a.selectbox("Commodity series", comms, format_func=name_of, key="ex_c")
        sx = b.selectbox("Sector series", secs, key="ex_s")
        lag = c_.slider("Planted lag (days)", 1, 10, 3, key="ex_lag")
        strength = d_.select_slider("Planted strength", options=[0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.10, 0.15], value=0.05, key="ex_str")
        seed = e_.number_input("Random seed", 1, 9999, 42, key="ex_seed")
        det, ccf, n = c_experiment(stamp, cx, sx, lag, strength, int(seed))
        rows = []
        for m in SY.METHODS:
            sig, dl = det[m]
            if strength == 0:
                outcome = "False alarm" if sig else "Correctly found nothing"
            else:
                outcome = ("Found it, correct lag" if (sig and dl == lag) else "Found it, wrong lag" if sig else "Missed it")
            rows.append({"Method": m, "Detected a relationship?": "Yes" if sig else "No",
                         "Lag it named": str(dl) if sig else "-", "Truth": f"lag {lag}" if strength > 0 else "nothing planted", "Outcome": outcome})
        show_df(pd.DataFrame(rows), key="ex_tab")
        fig = go.Figure(go.Bar(x=ccf["lag"], y=ccf["corr"], marker=dict(color=[BLUE if (k == lag and strength > 0) else GRAY for k in ccf["lag"]]),
                               hovertemplate="lag %{x}<br>correlation %{y:.4f}<extra></extra>"))
        band = float(ccf["band"].median())
        fig.add_hline(y=band, line=dict(color=MUTED, width=1, dash="dot"))
        fig.add_hline(y=-band, line=dict(color=MUTED, width=1, dash="dot"))
        show_fig(style(fig, 320, title="Cross-correlation of the artificial pair (planted lag highlighted)",
                       xtitle="Lag in days (positive: commodity first)", ytitle="Correlation", legend=False), "ex_fig")
        st.caption(f"{n:,} days. Change the seed to draw a different random rotation of the sector series.")


# --------------------------------------------------------------------------
# Page: Literature check
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def c_driesprong(stamp, oil, start, end):
    ret = S.aggregate(load_returns(stamp, False), "M").loc[start:end]
    rows = []
    for sid in ["SPX"] + list(C.SECTORS):
        if sid not in ret.columns or oil not in ret.columns:
            continue
        df = pd.concat([ret[sid].rename("y"), ret[oil].shift(1).rename("x")], axis=1).dropna()
        if len(df) < 48:
            continue
        xa = np.column_stack([np.ones(len(df)), df["x"]])
        res = S.ols(df["y"].to_numpy(), xa, hac_lags=S.nw_lags(len(df)))
        rows.append(dict(series=sid, alpha=float(res["beta"][1]), se=float(res["se"][1]), t=float(res["t"][1]),
                         p=float(res["p"][1]), r2=float(res["r2"]), n=len(df),
                         start=df.index[0].strftime("%Y-%m"), end=df.index[-1].strftime("%Y-%m")))
    return pd.DataFrame(rows)


def page_literature(stamp, meta):
    page_title("Literature check", "Driesprong, Jacobsen and Maat (2008), re-tested on U.S. sectors.")
    explain_body("driesprong")
    ret = load_returns(stamp, False)
    opts = [o for o in ("WTI_SPOT", "WTI", "BRENT") if o in ret.columns and ret[o].notna().sum() > 500]
    a, b = st.columns(2)
    oil = a.selectbox("Oil price series", opts, format_func=name_of, key="lit_oil")
    yrs = sorted({d.year for d in ret.index})
    lo, hi = b.select_slider("Sample period", options=yrs, value=(yrs[0], yrs[-1]), key="lit_years")
    tab = c_driesprong(stamp, oil, f"{lo}-01-01", f"{hi}-12-31")
    if not len(tab):
        st.warning("Not enough monthly data in this period.")
        return
    tab["label"] = [("S&P 500" if s == "SPX" else s) for s in tab["series"]]
    fig = go.Figure(go.Bar(x=tab["label"], y=tab["alpha"], marker=dict(color=[ORANGE if s == "SPX" else BLUE for s in tab["series"]]),
                           error_y=dict(type="data", array=1.96 * tab["se"], color=MUTED, thickness=1.2, width=3),
                           customdata=np.column_stack([tab["t"], tab["p"], tab["n"]]),
                           hovertemplate="%{x}<br>alpha %{y:.4f}<br>t = %{customdata[0]:.2f}<br>p = %{customdata[1]:.3f}<br>%{customdata[2]:.0f} months<extra></extra>"))
    show_fig(style(fig, 380, title="Next-month return per unit of this month's oil return (bars: 95% confidence interval)",
                   ytitle="alpha", legend=False), "lit_fig")
    v = pd.DataFrame({"Series": tab["label"], "alpha": tab["alpha"].round(4), "t": tab["t"].round(2), "p-value": tab["p"].map(fmt_p),
                      "R²": tab["r2"].map(lambda z: fmt_pct(z, 2)), "Months": tab["n"], "From": tab["start"], "To": tab["end"]})
    show_df(v, key="lit_tab")
    neg = int((tab["alpha"] < 0).sum())
    sig_neg = int(((tab["alpha"] < 0) & (tab["p"] < 0.05)).sum())
    mk = tab[tab["series"] == "SPX"]
    line = ""
    if len(mk):
        m = mk.iloc[0]
        line = (f" For the S&P 500, alpha is {m['alpha']:+.3f} (t = {m['t']:.2f}): a 10% rise in oil this month goes with a "
                f"{10 * m['alpha']:+.2f}% change in next month's return.")
    st.markdown(f"**Reading.** {neg} of {len(tab)} series have a negative alpha, the direction the paper reports, and {sig_neg} "
                f"are significant at 5%.{line} The paper's sample ended in 2003 and covered national stock indices; "
                "this table uses U.S. sector ETFs, so matching signs with weaker significance would be consistent with an effect "
                "that has faded since publication. Move the period slider to compare early and late samples.")


# --------------------------------------------------------------------------
# Page: Formula library
# --------------------------------------------------------------------------
def page_library(stamp, meta):
    page_title("Formula library", "Every statistic on the platform, with its formula and how to read it.")
    q = st.text_input("Search", "", placeholder="for example: Granger, roll, R-squared")
    groups = {}
    for k, e in G.items():
        groups.setdefault(e.get("group", "Other"), []).append((k, e))
    for gname, items in groups.items():
        hits = [(k, e) for k, e in items if not q or q.lower() in (e["title"] + e["plain"]).lower()]
        if not hits:
            continue
        st.subheader(gname)
        for k, e in hits:
            with st.expander(e["title"], expanded=bool(q)):
                st.write(e["plain"])
                if e.get("formula"):
                    st.latex(e["formula"])
                if e.get("read"):
                    st.markdown("**How to read it:** " + e["read"].replace("{value}", "the value").replace("{p}", "p").replace("{lag}", "k")
                                .replace("{r2pct}", "the squared correlation").replace("{pct}", "that share").replace("{pct_effect}", "that percentage")
                                .replace("{lags}", "K").replace("{control}", "the rate"))
                if e.get("caution"):
                    st.markdown("**Watch out:** " + e["caution"])


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
def show_ticker(stamp, meta):
    try:
        ret = load_returns(stamp, False)
        last = ret.index[-1]
        rows = [(cid, COMMODITY_COLORS.get(cid, INK), float(ret[cid].iloc[-1]) if cid in ret else None) for cid in C.COMMODITIES]
        rows += [(sid, SECTOR_COLORS.get(sid, INK), float(ret[sid].iloc[-1]) if sid in ret else None) for sid in C.SECTORS]
        if "SPX" in ret:
            rows.append(("S&P 500", INK, float(ret["SPX"].iloc[-1])))
        st.markdown(ticker_html(rows, f"{last:%d %b %Y}".upper()), unsafe_allow_html=True)
    except Exception:
        pass


def main():
    choose_dataset()
    if not D.has_table("returns", C.DB_PATH):
        setup_screen()
    stamp = db_stamp()
    meta = D.load_meta(C.DB_PATH)
    st.session_state["_pages"] = PAGES
    nav_box = st.sidebar.container(key="navbox")
    nav_box.markdown(f'<div class="brand">Commodity<br>Lead-Lag</div><div class="brand-sub"><i></i>Data through {meta.get("last_date", "n/a")}</div>',
                     unsafe_allow_html=True)
    page = nav_box.radio("Section", PAGES, label_visibility="collapsed", key="nav")
    if C.SNAPSHOT_DB.exists():
        st.sidebar.segmented_control("Dataset", [LATEST_OPT, SNAP_OPT], default=LATEST_OPT, key="dataset",
                                     help="Latest updates itself after every trading day. The 25 Nov snapshot is frozen: "
                                          "it holds data through 25 Nov 2026, the data behind the numbers quoted in the written report.")
        if C.DB_PATH.current() == C.SNAPSHOT_DB:
            st.sidebar.caption("Frozen research snapshot: matches the written report.")
    if page != "Overview":
        show_ticker(stamp, meta)
    if meta.get("demo") == "1":
        st.markdown('<div class="banner"><b>Demo data.</b> This database holds simulated prices with a few planted relationships, '
                    'not real markets. Use "Refresh data" at the bottom of Data and cleaning to download real prices.</div>', unsafe_allow_html=True)
    if not D.has_table("pair_summary", C.DB_PATH) and page not in ("Overview",):
        st.info("The pair scan has not been run yet, so some panels are empty. Run it from the bottom of Data and cleaning.")
    {"Overview": page_overview, "Data and cleaning": page_data, "Pair explorer": page_pair, "Lead-lag model": page_model, "Shock lab": page_shock, "Relationship map": page_map,
     "Scan and findings": page_scan, "Method validation": page_validation,
     "Literature check": page_literature, "Formula library": page_library}[page](stamp, meta)
    st.sidebar.markdown("---")
    st.sidebar.caption("Research tool for an independent study project; not investment advice.")


main()
