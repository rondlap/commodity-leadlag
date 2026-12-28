"""Streamlit page for the lead-lag model: one pair, all pairs, the network, and your own data."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import config as C
from . import data as D
from . import detector as DT
from . import model as M
from .ui import (page_title, AQUA, BLUE, DIVERGING, GRAY, MUTED, ORANGE, RED, SEQUENTIAL, explain_btn, fmt_num, fmt_p, fmt_pct,
                 show_df, show_fig, stat, style)

UNIT = DT.UNIT
GRADE_CLASS = {"Strong": "pill-strong", "Moderate": "pill-moderate", "Tentative": "pill-fragile", "Not detected": "pill-none"}


def _name(sid):
    m = C.all_series().get(sid)
    return m["name"] if m else str(sid)


@st.cache_resource(show_spinner="Fitting the model...")
def c_fit(stamp, mask, freq, target, c, s, use_ctrl, n_boot, ic):
    x, y, ctrl = DT.db_pair(c, s, freq, target, use_ctrl, mask)
    return DT.detect(x, y, ctrl, DT.spec_for(freq, n_boot, ic=ic), c, s)


@st.cache_data(show_spinner=False)
def c_table(stamp, name):
    return D.read_table(name, C.DB_PATH) if D.has_table(name, C.DB_PATH) else pd.DataFrame()


def _band(fig, x, lo, hi, color):
    fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(hi) + list(lo)[::-1], fill="toself", fillcolor=color,
                             opacity=0.18, line=dict(width=0), hoverinfo="skip", showlegend=False))


# --------------------------------------------------------------------------
# One fitted model
# --------------------------------------------------------------------------
def render_result(res: M.LeadLagResult, cc: dict, key: str, x_label: str, y_label: str):
    u = res.spec.unit
    v, po, ir, ge, g = res.verdict, res.posterior, res.irf, res.geweke, res.granger
    if v.get("caution"):
        st.warning(v["caution"])
    tabs = st.tabs(["Verdict", "Impulse responses", "Which lag?", "Over time", "Volatility",
                    "Equations and diagnostics", "Cross-checks", "Full report"])

    with tabs[0]:
        st.markdown(f"<span class='pill {GRADE_CLASS[v['grade']]}'>{v['grade']}</span> **{v['direction']}** &nbsp; "
                    f"<span class='note'>evidence grade for {x_label} leading {y_label} ({v['checks_passed']} of 5 checks passed)</span>", unsafe_allow_html=True)
        cols = st.columns(4)
        stat(cols[0], f"P({x_label} leads)", fmt_num(po["xy"]["p_lead"]), "lag_posterior")
        stat(cols[1], "Granger test (robust p)", fmt_p(g["xy"]["p_robust"]), "granger_robust", p=fmt_p(g["xy"]["p_robust"]))
        stat(cols[2], "Delayed response (pure lead)", f"{ir['xy']['delayed_pure']:+.4f}", "pure_lead")
        stat(cols[3], "Delayed share of the link", fmt_pct(ge["share_xy"]), "geweke")
        st.subheader("The five checks")
        show_df(pd.DataFrame([{"Passed": "Yes" if ok else "No", "Check": text} for ok, text in v["reasons"]]), key=f"{key}_chk")
        explain_btn("model_verdict", "How is the verdict decided?")
        if v["grade"] != "Not detected":
            st.markdown(f"**Estimated lag.** {v['lag_text']}.")
        st.subheader("Where the link between the two sits")
        parts = [(f"{x_label} leads", ge["share_xy"], BLUE), (f"{y_label} leads", ge["share_yx"], ORANGE), (f"Same {u}", ge["share_inst"], GRAY)]
        fig = go.Figure()
        for lab, val, col in parts:
            fig.add_trace(go.Bar(y=["Link"], x=[val], name=lab, orientation="h", marker=dict(color=col),
                                 hovertemplate=lab + ": %{x:.1%}<extra></extra>"))
        fig.update_layout(barmode="stack")
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        fig.update_yaxes(visible=False)
        show_fig(style(fig, 150), f"{key}_gew")
        st.caption(f"Geweke decomposition. {x_label} leading accounts for {fmt_pct(ge['share_xy'])} of the total linear link, "
                   f"{y_label} leading for {fmt_pct(ge['share_yx'])}, and same-{u} co-movement for {fmt_pct(ge['share_inst'])}.")
        f = res.forecast
        st.subheader(f"Next-{u} forecast for {y_label}")
        cols = st.columns(3)
        cols[0].metric("Expected return", f"{100 * f['mean']:+.3f}%")
        cols[1].metric(f"Of which from lagged {x_label}", f"{100 * f['lead_part']:+.3f}%")
        cols[2].metric("Forecast standard deviation", f"{100 * f['sd']:.2f}%")
        st.caption(f"As of {f['as_of']:%d %b %Y}." if isinstance(f["as_of"], pd.Timestamp) else "")

    with tabs[1]:
        explain_btn("irf", "What is an impulse response?")
        which = st.radio("Direction", [f"{x_label} surprise → {y_label}", f"{y_label} surprise → {x_label}"], horizontal=True, key=f"{key}_irfdir")
        q = ir["xy"] if which.startswith(x_label) else ir["yx"]
        h = np.arange(len(q["total"]))
        show_h = h <= res.p + 6
        cA, cB = st.columns(2)
        for col, kind, title, color in ((cA, "total", "Total response", BLUE), (cB, "pure", "Pure lead response", AQUA)):
            fig = go.Figure()
            hh = h[show_h] if kind == "total" else h[show_h][1:]
            sl = slice(0, show_h.sum()) if kind == "total" else slice(1, show_h.sum())
            err = None
            if f"{kind}_lo" in q:
                err = dict(type="data", symmetric=False, array=q[f"{kind}_hi"][sl] - q[kind][sl], arrayminus=q[kind][sl] - q[f"{kind}_lo"][sl],
                           color=MUTED, thickness=1.2, width=3)
            fig.add_trace(go.Bar(x=hh, y=q[kind][sl], marker=dict(color=color), error_y=err,
                                 hovertemplate=f"{u} %{{x}}<br>response %{{y:.5f}}<extra></extra>"))
            with col:
                show_fig(style(fig, 340, title=title, xtitle=f"{u.capitalize()}s after the surprise", ytitle="Response to a 1-unit surprise", legend=False), f"{key}_irf_{kind}")
        explain_btn("pure_lead", "Total versus pure lead")
        cols = st.columns(4)
        cols[0].metric(f"Same-{u} response", f"{q['instant']:+.4f}")
        cols[1].metric("Delayed response (pure lead)", f"{q['delayed_pure']:+.4f}",
                       delta=f"{int(100 * res.spec.ci)}% band {q['delayed_pure_lo']:+.4f} to {q['delayed_pure_hi']:+.4f}" if "delayed_pure_lo" in q else None, delta_color="off", delta_arrow="off")
        cols[2].metric("Bootstrap p-value", fmt_p(q.get("delayed_pure_p", np.nan)))
        cols[3].metric("Mean delay", f"{q['mean_delay']:.2f} {u}s")
        st.caption(f"Bands are {int(100 * res.spec.ci)}% wild-bootstrap intervals from {res.spec.n_boot} replications. "
                   f"VARX({res.p}) model; a 1-unit surprise is a 1 percentage-point unexpected return.")
        explain_btn("wild_bootstrap", "How are the bands made?")

    with tabs[2]:
        explain_btn("lag_posterior", "How is this calculated?")
        cA, cB = st.columns(2)
        for col, k, lab, color in ((cA, "xy", f"{x_label} leads {y_label}", BLUE), (cB, "yx", f"{y_label} leads {x_label}", ORANGE)):
            q = po[k]
            t = q["table"]
            fig = go.Figure(go.Bar(x=["none"] + [str(int(i)) for i in t["lag"]], y=[q["p_none"]] + list(t["posterior"]),
                                   marker=dict(color=[GRAY] + [color] * len(t)), hovertemplate="lag %{x}<br>probability %{y:.3f}<extra></extra>"))
            fig.update_yaxes(range=[0, 1.02])
            with col:
                show_fig(style(fig, 330, title=lab, xtitle=f"Lag in {u}s ('none' = no lead)", ytitle="Posterior probability", legend=False), f"{key}_post_{k}")
                st.markdown(f"P(lead) = **{q['p_lead']:.3f}**. " + (f"Most likely lag: **{q['mode']}** ({fmt_pct(q['mode_prob'], 0)} given a lead; 90% set {q['credible_90']})."
                                                                   if q["p_lead"] >= 0.05 else "The data favour no lead."))
        pk = ir["xy"]
        if "peak_lag_dist" in pk:
            st.caption(f"Bootstrap check on the lag: the largest delayed impulse response falls at lag {pk['peak_lag']} in "
                       f"{fmt_pct(pk['peak_lag_prob'], 0)} of bootstrap samples (90% set {pk['peak_lag_set']}).")

    with tabs[3]:
        explain_btn("tvp", "What is the time-varying lead?")
        if res.tvp is None:
            st.info("The time-varying lead was not estimated for this fit.")
        else:
            t = res.tvp
            p = t["path"]
            fig = go.Figure()
            _band(fig, p.index, p["lo"], p["hi"], BLUE)
            fig.add_trace(go.Scatter(x=p.index, y=p["beta"], mode="lines", line=dict(color=BLUE, width=2), name="Lead multiplier",
                                     hovertemplate="%{x|%b %Y}<br>multiplier %{y:.2f}<extra></extra>"))
            fig.add_hline(y=0, line=dict(color=MUTED, width=1))
            fig.add_hline(y=1, line=dict(color=MUTED, width=1, dash="dot"))
            bd = res.stability.get("break_date")
            if bd is not None and np.isfinite(res.stability["p"]) and res.stability["p"] < 0.05:
                fig.add_vline(x=bd, line=dict(color=RED, width=1.2, dash="dash"))
            show_fig(style(fig, 380, title=f"Strength of the lead of {x_label} over {y_label} through time", ytitle="Multiplier (1 = full-sample pattern, 0 = off)", legend=False), f"{key}_tvp")
            cols = st.columns(4)
            cols[0].metric("Test: lead is constant (p)", fmt_p(t["p_time_varying"]))
            cols[1].metric("Credibly present", fmt_pct(t["share_active"], 0), delta="share of the sample", delta_color="off", delta_arrow="off")
            cols[2].metric("Latest multiplier", f"{t['beta_now']:+.2f}", delta=f"s.e. {t['se_now']:.2f}", delta_color="off", delta_arrow="off")
            with cols[3]:
                st.metric("Break test (p)", fmt_p(res.stability["p"]))
                explain_btn("fluctuation")
            msg = ("The Kalman filter finds no evidence that the lead changed: a constant lead fits as well." if t["p_time_varying"] >= 0.05
                   else "The lead's strength changed over the sample; read the full-sample numbers as an average of different periods.")
            if bd is not None and np.isfinite(res.stability["p"]) and res.stability["p"] < 0.05:
                msg += f" The fluctuation test places the largest shift around {bd:%B %Y}." if isinstance(bd, pd.Timestamp) else ""
            st.markdown("**Reading.** " + msg)

    with tabs[4]:
        vo = res.volatility
        explain_btn("garch", "What is GARCH?")
        if not vo.get("y"):
            st.info("The volatility block needs at least 250 observations; it was not estimated at this frequency.")
        else:
            rows = []
            for eq, lab in (("y", y_label), ("x", x_label)):
                q = vo.get(eq)
                if q:
                    rows.append({"Series": lab, "Reaction to news (alpha)": round(q["alpha"], 4), "Memory (beta)": round(q["beta"], 4),
                                 "Persistence": round(q["persistence"], 4), f"Half-life ({u}s)": round(q["half_life"], 1)})
            show_df(pd.DataFrame(rows), key=f"{key}_garch")
            ann = {"day": 252, "week": 52, "month": 12}.get(u, 1)
            fig = go.Figure()
            for eq, lab, col in (("y", y_label, BLUE), ("x", x_label, ORANGE)):
                if vo.get(eq):
                    fig.add_trace(go.Scatter(x=res.resid.index, y=np.sqrt(vo[eq]["h"] * ann), mode="lines", name=lab, line=dict(color=col, width=1.4),
                                             hovertemplate="%{x|%b %Y}<br>%{y:.1%}<extra>" + lab + "</extra>"))
            fig.update_yaxes(tickformat=".0%")
            show_fig(style(fig, 340, title="Model-implied volatility of the unexplained moves (annualised)"), f"{key}_vol")
            st.subheader("Does turbulence spill over?")
            explain_btn("vol_lead", "What is a volatility lead?")
            rows = []
            for k, lab in (("xy", f"{x_label} → {y_label}"), ("yx", f"{y_label} → {x_label}")):
                q = vo.get(k)
                if q:
                    rows.append({"Direction": lab, "Spillover (gamma)": round(q["gamma"], 4), "Robust s.e.": round(q["se_gamma"], 4),
                                 "p-value": fmt_p(q["p"]), "Volatility lead?": "Yes" if q["p"] < 0.05 else "No"})
            show_df(pd.DataFrame(rows), key=f"{key}_volx")
            st.caption(f"Volatility-weighted Granger test (turbulent {u}s count for less): {x_label} leads p = {fmt_p(g['xy'].get('p_wls', np.nan))}, "
                       f"{y_label} leads p = {fmt_p(g['yx'].get('p_wls', np.nan))}.")

    with tabs[5]:
        explain_btn("model_var", "What is the model?")
        st.markdown(f"**VARX({res.p})**, {res.n:,} {u}s, {res.start:%b %Y} to {res.end:%b %Y}." if isinstance(res.start, pd.Timestamp) else f"**VARX({res.p})**, {res.n:,} observations.")
        cA, cB = st.columns(2)
        for col, eq, lab in ((cA, "y", f"Equation for {y_label}"), (cB, "x", f"Equation for {x_label}")):
            t = res.coef[res.coef["equation"] == eq].copy()
            t["term"] = t["term"].str.replace("x_l", f"{res.x_name} lag ").str.replace("y_l", f"{res.y_name} lag ").str.replace("_l1", " (lag 1)")
            t = pd.DataFrame({"Term": t["term"], "Coefficient": t["coef"].round(5), "Robust s.e.": t["se"].round(5),
                              "t": t["t"].round(2), "p": t["p"].map(fmt_p)})
            with col:
                st.markdown(f"**{lab}** (R² {fmt_pct(res.fit_stats['r2_' + eq], 2)})")
                show_df(t, key=f"{key}_coef_{eq}", height=330)
        st.subheader("Lag order")
        o = res.order.copy()
        show_df(pd.DataFrame({"Lags": o["lag"], "AIC": o["aic"].round(5), "BIC": o["bic"].round(5), "HQ": o["hq"].round(5),
                              "Chosen": np.where(o["lag"] == res.p, "used", "")}), key=f"{key}_order")
        explain_btn("model_order", "How is the order chosen?")
        st.subheader("Residual diagnostics")
        d = res.diagnostics
        rows = []
        for eq, lab in (("y", y_label), ("x", x_label)):
            q = d[eq]
            rows.append({"Equation": lab, "No leftover autocorrelation (p)": fmt_p(q["lb_p"]), "No volatility clustering (p)": fmt_p(q["arch_p"]),
                         "Same, after GARCH (p)": fmt_p(q.get("arch_p_std", np.nan)), "Skewness": round(q["skew"], 2),
                         "Kurtosis (normal = 3)": round(q["kurt"], 1), "Normal errors (p)": fmt_p(q["jb_p"])})
        show_df(pd.DataFrame(rows), key=f"{key}_diag")
        st.caption(f"Small p-values mean the assumption fails. Volatility clustering and fat tails are expected in returns and are why every test "
                   f"uses robust standard errors or the wild bootstrap. Largest VAR root: {d['max_root']:.3f} (stable below 1).")
        if res.oos:
            q = res.oos
            st.subheader("Out-of-sample forecast test")
            cols = st.columns(4)
            stat(cols[0], "OOS R² vs model without the leader", fmt_pct(q["oos_r2_vs_control"], 3), "oos_r2")
            stat(cols[1], "Clark-West p", fmt_p(q["cw_p"]), "clark_west", p=fmt_p(q["cw_p"]))
            cols[2].metric("Direction hit rate", fmt_pct(q["hit_full"]))
            cols[3].metric("Forecasts made", f"{q['n_oos']:,}")

    with tabs[6]:
        st.write("Two checks that do not depend on the model's form. Agreement with the model is evidence that a detected lead is not an artefact.")
        s = cc.get("surrogate")
        if s:
            explain_btn("surrogate", "What is the surrogate test?")
            t = s["table"]
            fig = go.Figure(go.Bar(x=t["lag"], y=t["corr"], marker=dict(color=[GRAY if abs(c) < b else BLUE for c, b in zip(t["corr"], t["band"])]),
                                   hovertemplate="lag %{x}<br>correlation %{y:.4f}<extra></extra>"))
            fig.add_trace(go.Scatter(x=t["lag"], y=t["band"], mode="lines", line=dict(color=MUTED, width=1, dash="dot"), hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=t["lag"], y=-t["band"], mode="lines", line=dict(color=MUTED, width=1, dash="dot"), hoverinfo="skip"))
            show_fig(style(fig, 330, title="Pre-whitened cross-correlation with surrogate 95% band", xtitle=f"Lag in {u}s (positive: {x_label} first)",
                           ytitle="Correlation", legend=False), f"{key}_surr")
            cols = st.columns(3)
            cols[0].metric(f"{x_label} leads (p)", fmt_p(s["p_lead"]), delta=f"largest at lag {s['lead_lag']}", delta_color="off", delta_arrow="off")
            cols[1].metric(f"{y_label} leads (p)", fmt_p(s["p_follow"]), delta=f"largest at lag {-s['follow_lag']}", delta_color="off", delta_arrow="off")
            cols[2].metric("Asymmetry (p)", fmt_p(s["p_asymmetry"]))
        sp = cc.get("spectral")
        if sp is not None and len(sp["bands"]):
            st.subheader("Fast and slow movements")
            explain_btn("coherence", "What are coherence and phase?")
            b = sp["bands"]
            show_df(pd.DataFrame({f"Cycle length ({u}s)": b["band"], "Coherence": b["coherence"].round(3), "5% significance level": b["threshold"].round(3),
                                  "Significant": np.where(b["significant"], "Yes", "No"),
                                  f"{x_label} ahead by ({u}s)": b["lead"].round(2)}), key=f"{key}_coh")

    with tabs[7]:
        text = DT.full_report(res, cc)
        st.download_button("Download the report (text)", text.encode(), f"{res.x_name}_{res.y_name}_leadlag_report.txt", "text/plain", key=f"{key}_dl")
        st.code(text, language=None)


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def section_pair(stamp):
    ret_cols = D.load_returns(C.DB_PATH).columns
    comms = [c for c in C.COMMODITIES if c in ret_cols]
    secs = [s for s in C.SECTORS if s in ret_cols]
    a, b, c_, d_ = st.columns([2, 2, 2, 2])
    c = a.selectbox("Commodity (candidate leader)", comms, format_func=_name, key="m_c")
    s = b.selectbox("Sector ETF (candidate follower)", secs, format_func=lambda k: f"{C.SECTORS[k]['name']} ({k})", key="m_s")
    freq = c_.radio("Frequency", list(C.FREQ), format_func=lambda k: C.FREQ[k]["label"], horizontal=True, key="m_f")
    target = d_.radio("Sector return", list(C.TARGETS), format_func=lambda k: "Raw" if k == "raw" else "Minus S&P 500", horizontal=True, key="m_t")
    with st.expander("Model settings"):
        e, f, g, h = st.columns(4)
        use_ctrl = e.toggle("Control for market, dollar, VIX, rates", True, key="m_ctl")
        mask = f.toggle("Mask futures roll days", True, key="m_mask")
        n_boot = g.select_slider("Bootstrap replications", [200, 500, 1000, 2000], 500, key="m_boot")
        ic = h.selectbox("Lag order chosen by", ["aic", "bic", "hq"], format_func=str.upper, key="m_ic")
    try:
        res, cc = c_fit(stamp, mask, freq, target, c, s, use_ctrl, n_boot, ic)
    except Exception as exc:
        st.warning(f"The model could not be fitted for this pair at this frequency: {exc}")
        return
    hyp = C.HYPOTHESES.get((c, s))
    st.markdown(f"### {_name(c)} → {C.SECTORS[s]['name']} ({s})")
    if hyp:
        st.caption(f"Economic link ({hyp[0]}): {hyp[1]}")
    render_result(res, cc, "mp", _name(c), s)


def section_scan(stamp):
    ms = c_table(stamp, "model_summary")
    if not len(ms):
        st.warning("The model has not been fitted to all pairs yet. Run `python -m leadlag.build --model`, or use the rebuild panel at the bottom of Data and cleaning.")
        return
    a, b, c_ = st.columns(3)
    freq = a.radio("Frequency", list(C.FREQ), format_func=lambda k: C.FREQ[k]["label"], horizontal=True, key="ms_f")
    target = b.radio("Sector return measured as", list(C.TARGETS), format_func=lambda k: C.TARGETS[k], key="ms_t")
    metric = c_.selectbox("Colour the grid by", ["Probability the commodity leads", "Delayed response (pure lead)", "Delayed share of the link",
                                                  "Probability the sector leads"], key="ms_m")
    d = ms[(ms["freq"] == freq) & (ms["target"] == target)].copy()
    u = UNIT[freq]
    comms = [c for c in C.COMMODITIES if c in set(d["commodity"])]
    secs = [s for s in C.SECTORS if s in set(d["sector"])]
    col, scale, zmid, zmax = {"Probability the commodity leads": ("post_lead", SEQUENTIAL, None, 1), "Delayed response (pure lead)": ("irf_delayed_pure", DIVERGING, 0, None),
                              "Delayed share of the link": ("share_xy", SEQUENTIAL, None, None), "Probability the sector leads": ("post_rev", SEQUENTIAL, None, 1)}[metric]
    piv = lambda v: d.pivot(index="commodity", columns="sector", values=v).reindex(index=comms, columns=secs)  # noqa: E731
    z, gr = piv(col), piv("grade")
    mark = gr.replace({"Strong": "●", "Moderate": "◐", "Tentative": "○", "Not detected": ""}).fillna("")
    text = z.round(2).astype(str).where(z.notna(), "") + " " + mark
    lim = float(np.nanmax(np.abs(z.to_numpy()))) if zmid == 0 else None
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=secs, y=[_name(c) for c in comms], colorscale=scale, zmid=zmid,
                               zmin=-lim if lim else 0, zmax=lim if lim else zmax, xgap=2, ygap=2, text=text.to_numpy(), texttemplate="%{text}",
                               textfont=dict(size=11), customdata=np.dstack([gr.fillna("not fitted").to_numpy(), piv("gx_q").to_numpy(), piv("post_lag").to_numpy()]),
                               hovertemplate="%{y} → %{x}<br>" + metric + ": %{z:.3f}<br>grade: %{customdata[0]}<br>Granger q: %{customdata[1]:.3f}<br>most likely lag: %{customdata[2]}<extra></extra>",
                               colorbar=dict(thickness=12, len=0.8)))
    fig.update_yaxes(autorange="reversed")
    show_fig(style(fig, 470, legend=False), "ms_heat")
    st.caption("Marks: ● strong, ◐ moderate, ○ tentative evidence that the commodity leads the sector.")
    n = len(d)
    cols = st.columns(4)
    if freq == "M":
        st.warning(f"Monthly fits use about {int(d['n'].median())} observations per pair and {n} pairs are tested at once. "
                   "False-discovery control limits, but does not remove, lucky hits: treat monthly detections as candidates to "
                   "re-test at weekly or daily frequency, not as findings.")
    cols[0].metric("Pairs fitted", n)
    cols[1].metric("Commodity leads (q < 0.10)", int((d["gx_q"] < 0.10).sum()))
    cols[2].metric("Sector leads (q < 0.10)", int((d["gy_q"] < 0.10).sum()))
    cols[3].metric("Volatility lead (p < 0.01)", int((d["vol_lead_p"] < 0.01).sum()) if "vol_lead_p" in d else 0)
    st.subheader("Detections")
    keep = d[d["grade"] != "Not detected"].sort_values(["checks_passed", "post_lead"], ascending=False)
    if not len(keep):
        st.info(f"The model detects no commodity lead at the {C.FREQ[freq]['label'].lower()} frequency for this target after false-discovery control.")
    else:
        show_df(pd.DataFrame({"Commodity": keep["commodity"].map(_name), "Sector": keep["sector"], "Grade": keep["grade"], "Direction": keep["direction"],
                              "P(lead)": keep["post_lead"].round(3), f"Lag ({u}s)": keep["post_lag"].astype("Int64"),
                              "Delayed response": keep["irf_delayed_pure"].round(4), "Granger q": keep["gx_q"].map(fmt_p),
                              "OOS R²": keep["oos_r2"].map(lambda v: fmt_pct(v, 2)) if "oos_r2" in keep else "n/a",
                              "Stable (p)": keep["break_p"].map(fmt_p), "Checks": keep["checks_passed"]}), key="ms_short")
        explain_btn("model_verdict", "How is the grade decided?")
    st.subheader("Direction of every pair")
    dc = d["direction"].value_counts().rename_axis("Direction").reset_index(name="Pairs")
    show_df(dc, key="ms_dir")
    st.markdown(f"**Reading.** The typical pair's link is {fmt_pct(float(d['share_inst'].median()), 0)} same-{u} co-movement; the commodity-leads share is "
                f"{fmt_pct(float(d['share_xy'].median()), 1)} and the sector-leads share {fmt_pct(float(d['share_yx'].median()), 1)} (medians).")
    mc = c_table(stamp, "model_mc")
    if len(mc):
        with st.expander("How reliable are the model's detection rules? (planted-lag validation)"):
            null = mc[mc["strength"] == 0].groupby("method")["detect_rate"].mean()
            pw = mc[mc["strength"] > 0].groupby(["method", "strength"])[["detect_rate", "correct_rate"]].mean().reset_index()
            st.markdown("False-alarm rate when nothing is planted: " + "; ".join(f"{m.replace('Model: ', '')} {fmt_pct(float(v), 1)}" for m, v in null.items()) + ".")
            t = pw.pivot(index="strength", columns="method", values="detect_rate").round(2).reset_index()
            t.columns = ["Planted strength"] + [c.replace("Model: ", "") for c in t.columns[1:]]
            show_df(t, key="ms_mc")
            st.caption(f"Detection rate by planted strength, averaged over planted lags of 1, 3 and 5 days; {int(mc['n_sims'].iloc[0])} simulations per cell on "
                       f"{_name(mc['base_commodity'].iloc[0])} and {mc['base_sector'].iloc[0]} returns.")
    with st.expander("Full model table and download"):
        show_df(d.round(5), key="ms_full", height=420)
        st.download_button("Download all model results (CSV)", ms.to_csv(index=False).encode(), "model_summary.csv", "text/csv")


def section_network(stamp):
    nodes, edges = c_table(stamp, "network_nodes"), c_table(stamp, "network_edges")
    if not len(nodes):
        st.warning("The network has not been built yet. Run `python -m leadlag.detector network`.")
        return
    explain_btn("network", "What is the net-lead score?")
    setting = st.radio("Version", ["market-adjusted", "raw"], horizontal=True, key="nw_set",
                       format_func=lambda k: "After removing yesterday's market, dollar, VIX and yields" if k == "market-adjusted" else "Raw returns")
    nd = nodes[nodes["setting"] == setting].sort_values("net_lead")
    ed = edges[edges["setting"] == setting]
    kind = {k: v["kind"] for k, v in C.all_series().items()}
    colors = [BLUE if kind.get(s) == "commodity" else ORANGE if kind.get(s) == "sector" else GRAY for s in nd["series"]]
    fig = go.Figure(go.Bar(y=[_name(s) for s in nd["series"]], x=nd["net_lead"], orientation="h", marker=dict(color=colors),
                           customdata=np.column_stack([nd["leads"], nd["follows"]]),
                           hovertemplate="%{y}<br>net lead %{x:.4f}<br>significantly leads %{customdata[0]} series, follows %{customdata[1]}<extra></extra>"))
    show_fig(style(fig, 620, title="Net-lead score: positive = tends to move first", xtitle="Sent minus received predictive strength", legend=False), "nw_bar")
    st.caption("Blue: commodities. Orange: sector ETFs. Grey: market-wide series.")
    order = list(nd["series"][::-1])
    z = ed.pivot(index="leader", columns="follower", values="f").reindex(index=order, columns=order)
    sg = ed.pivot(index="leader", columns="follower", values="significant").reindex(index=order, columns=order)
    fig = go.Figure(go.Heatmap(z=z.to_numpy(), x=order, y=order, colorscale=SEQUENTIAL, xgap=1, ygap=1,
                               text=sg.replace({1: "●", 0: ""}).fillna("").to_numpy(), texttemplate="%{text}",
                               hovertemplate="%{y} leads %{x}<br>strength %{z:.4f}<extra></extra>", colorbar=dict(thickness=12, len=0.8)))
    fig.update_yaxes(autorange="reversed")
    show_fig(style(fig, 620, title="Who leads whom (row leads column; ● = survives false-discovery control)", legend=False), "nw_heat")
    top = ed[ed["significant"] == 1].sort_values("f", ascending=False).head(25)
    st.subheader("Strongest surviving links")
    show_df(pd.DataFrame({"Leader": top["leader"].map(_name), "Follower": top["follower"].map(_name), "Strength (F)": top["f"].round(4),
                          "Lag with largest effect (days)": top["top_lag"], "Sum of lag coefficients": top["sum_beta"].round(4), "q-value": top["q"].map(fmt_p)}), key="nw_top")
    explain_btn("nonsync", "Why do equities appear to lead futures?")


def section_own():
    st.write("Upload a CSV with a date column and one column per series (prices or returns). The same model is fitted to any two columns.")
    up = st.file_uploader("CSV file", type=["csv"], key="own_file")
    if up is None:
        return
    a, b = st.columns(2)
    is_ret = a.toggle("Columns already contain returns (not prices)", False, key="own_ret")
    unit = b.selectbox("One row is one", ["day", "week", "month", "period"], key="own_unit")
    try:
        r = DT.load_csv(up, is_ret)
    except Exception as exc:
        st.error(f"Could not read the file: {exc}")
        return
    cols = [c for c in r.columns if r[c].notna().sum() >= 60]
    if len(cols) < 2:
        st.error("At least two numeric columns with 60 or more observations are needed.")
        return
    c1, c2, c3 = st.columns(3)
    xc = c1.selectbox("Candidate leader", cols, key="own_x")
    yc = c2.selectbox("Candidate follower", [c for c in cols if c != xc], key="own_y")
    ctrl = c3.multiselect("Controls (optional)", [c for c in cols if c not in (xc, yc)], key="own_c")
    lag = st.slider("Largest lag to consider", 1, 20, 10 if unit == "day" else 6, key="own_lag")
    try:
        with st.spinner("Fitting the model..."):
            res, cc = DT.detect(r[xc], r[yc], r[ctrl] if ctrl else None, M.ModelSpec(max_lag=lag, n_boot=500, unit=unit,
                                                                                     tvp_block=5 if unit == "day" else 1), str(xc), str(yc))
    except Exception as exc:
        st.warning(f"The model could not be fitted: {exc}")
        return
    render_result(res, cc, "own", str(xc), str(yc))


def page_model(stamp, meta):
    page_title("Lead-lag model", "One statistical model for a pair, every pair, the whole network, or your own file.")
    st.write("A single statistical model of who moves first. It estimates how the two series depend on each other's past, turns that into "
             "the expected path after a surprise, gives a probability that a lead exists and at which lag, and tracks how the lead changed over time.")
    explain_btn("model_var", "What is the model?")
    section = st.radio("View", ["One pair", "All pairs", "Who leads whom", "Your own data"], horizontal=True, key="m_view", label_visibility="collapsed")
    if section == "One pair":
        section_pair(stamp)
    elif section == "All pairs":
        section_scan(stamp)
    elif section == "Who leads whom":
        section_network(stamp)
    else:
        section_own()
