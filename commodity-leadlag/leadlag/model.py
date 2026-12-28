"""The lead-lag model: a fully specified statistical model of who moves first.

For a candidate leader x and follower y (both stationary returns) the model is
a bivariate vector autoregression with exogenous controls (VARX):

    x_t = c_x + sum_{i=1..p} a_i x_{t-i} + sum_{i=1..p} b_i y_{t-i} + g_x' w_{t-1} + u_{x,t}
    y_t = c_y + sum_{i=1..p} d_i x_{t-i} + sum_{i=1..p} f_i y_{t-i} + g_y' w_{t-1} + u_{y,t}

    (u_x, u_y)_t ~ (0, Sigma_t),   Sigma_t driven by GARCH(1,1) variances

"x leads y" is the statement d_1..d_p != 0; "y leads x" is b_1..b_p != 0; the
same-period link is the correlation of u_x and u_y. Everything the model
reports is a function of these parameters:

    order selection       p by AIC / BIC / Hannan-Quinn on a common sample
    Granger tests         robust Wald tests of d = 0 and of b = 0
    Geweke feedback       how much of the total linear dependence is
                          x-leads-y, y-leads-x, and same-period
    impulse responses     the path of y after a 1-unit surprise in x, with
                          wild-bootstrap confidence bands
    lag estimate          Bayesian posterior over "no lead" and each single lag
    volatility block      GARCH(1,1) per equation; GARCH-X test of a volatility lead
    time variation        Kalman-filtered lead multiplier; fluctuation (break) test
    forecast evaluation   expanding-window out-of-sample test (Clark-West)
    diagnostics           residual autocorrelation, ARCH effects, normality, stability

Sign convention (same as the rest of the platform): a positive lag means x
moved first. `docs/MODEL.md` gives the full specification and the formulas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats as S
from .garch import fit_garch, garch_x_test
from .kalman import tvp_lead


@dataclass
class ModelSpec:
    """Settings for one model fit."""
    max_lag: int = 10            # largest VAR order considered
    ic: str = "aic"              # order chosen by "aic", "bic" or "hq"
    fixed_lag: int | None = None  # skip selection and use this order
    horizon: int | None = None   # impulse-response horizon (default: order + 10)
    n_boot: int = 300            # wild-bootstrap replications (0 = no bands)
    ci: float = 0.95             # confidence level of the bands
    seed: int = 0
    garch: bool = True           # fit the volatility block
    tvp: bool = True             # fit the time-varying lead
    tvp_block: int = 1           # periods per Kalman block (5 is sensible for daily data)
    oos: bool = True             # run the out-of-sample evaluation
    min_train: int | None = None
    refit: int | None = None
    unit: str = "period"         # name of one time step, for reports


# --------------------------------------------------------------------------
# Building the system
# --------------------------------------------------------------------------
def build_system(x: pd.Series, y: pd.Series, controls: pd.DataFrame | None, p: int):
    """Regression table shared by both equations.

    Gaps INSIDE a series (masked futures-roll days) are treated as zero when
    the value is used as a lag, and the row is dropped when the value is the
    dependent variable - the same rule as `stats.design`.
    """
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).astype(float)
    xz, yz = S.zero_fill_inside(df["x"]), S.zero_fill_inside(df["y"])
    cols = {"y": df["y"], "x": df["x"], "const": pd.Series(1.0, index=df.index)}
    ylags, xlags, ctrl = [], [], []
    for j in range(1, p + 1):
        cols[f"y_l{j}"] = yz.shift(j)
        ylags.append(f"y_l{j}")
    for j in range(1, p + 1):
        cols[f"x_l{j}"] = xz.shift(j)
        xlags.append(f"x_l{j}")
    if controls is not None:
        for c in controls.columns:
            cols[f"{c}_l1"] = controls[c].reindex(df.index).astype(float).shift(1)
            ctrl.append(f"{c}_l1")
    frame = pd.DataFrame(cols).replace([np.inf, -np.inf], np.nan).dropna()
    return frame, ylags, xlags, ctrl


def order_table(frame, ylags, xlags, ctrl, max_lag: int) -> pd.DataFrame:
    """Information criteria for every VAR order on one common sample."""
    yx = frame[["x", "y"]].to_numpy()
    n = len(frame)
    rows = []
    for p in range(1, max_lag + 1):
        names = ["const"] + ylags[:p] + xlags[:p] + ctrl
        X = frame[names].to_numpy()
        beta = np.linalg.pinv(X.T @ X) @ (X.T @ yx)
        u = yx - X @ beta
        sign, logdet = np.linalg.slogdet(u.T @ u / n)
        if sign <= 0:
            continue
        k = 2 * len(names)
        rows.append(dict(lag=p, aic=logdet + 2 * k / n, bic=logdet + k * math.log(n) / n,
                         hq=logdet + 2 * k * math.log(math.log(n)) / n, n=n))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Impulse responses
# --------------------------------------------------------------------------
def ma_matrices(A: np.ndarray, horizon: int) -> np.ndarray:
    """Moving-average matrices Psi_0..Psi_H from VAR matrices.
    A has shape (..., p, 2, 2); the result has shape (..., H+1, 2, 2)."""
    p = A.shape[-3]
    lead = A.shape[:-3]
    psi = np.zeros(lead + (horizon + 1, 2, 2))
    psi[..., 0, :, :] = np.eye(2)
    for h in range(1, horizon + 1):
        acc = np.zeros(lead + (2, 2))
        for i in range(1, min(h, p) + 1):
            acc = acc + psi[..., h - i, :, :] @ A[..., i - 1, :, :]
        psi[..., h, :, :] = acc
    return psi


def responses(A: np.ndarray, sigma: np.ndarray, horizon: int) -> dict:
    """Responses to a 1-unit surprise, for both directions and both identifications.

    total   the surprise in the leader comes with its usual same-period move in
            the follower (generalised impulse response, Pesaran-Shin)
    pure    the surprise is the part of the leader's move that the follower did
            NOT share in the same period, so the follower starts at zero and any
            later response is information it had not yet priced
    Order of series is (x, y).
    """
    psi = ma_matrices(A, horizon)
    g = psi @ sigma[..., None, :, :]
    return dict(
        xy_total=g[..., 1, 0] / sigma[..., 0, 0][..., None],
        xy_pure=psi[..., 1, 0],
        yx_total=g[..., 0, 1] / sigma[..., 1, 1][..., None],
        yx_pure=psi[..., 0, 1],
    )


def response_stats(total: np.ndarray, pure: np.ndarray) -> dict:
    """Summaries of one response path (last axis = horizon 0..H)."""
    at = np.abs(total)
    denom = at.sum(-1)
    h = np.arange(total.shape[-1])
    with np.errstate(divide="ignore", invalid="ignore"):
        share = np.where(denom > 0, at[..., 1:].sum(-1) / denom, np.nan)
        delay = np.where(denom > 0, (at * h).sum(-1) / denom, np.nan)
    return dict(instant=total[..., 0], delayed_total=total[..., 1:].sum(-1), delayed_pure=pure[..., 1:].sum(-1),
                long_run=total.sum(-1), delayed_share=share, mean_delay=delay,
                peak_lag=np.abs(pure[..., 1:]).argmax(-1) + 1)


def _var_matrices(bx: np.ndarray, by: np.ndarray, p: int) -> np.ndarray:
    """Coefficient vectors (regressor order: const, y lags, x lags, controls) -> A_i."""
    lead = bx.shape[:-1]
    A = np.zeros(lead + (p, 2, 2))
    A[..., :, 0, 1] = bx[..., 1:1 + p]            # x equation, y lags
    A[..., :, 0, 0] = bx[..., 1 + p:1 + 2 * p]    # x equation, x lags
    A[..., :, 1, 1] = by[..., 1:1 + p]            # y equation, y lags
    A[..., :, 1, 0] = by[..., 1 + p:1 + 2 * p]    # y equation, x lags
    return A


# --------------------------------------------------------------------------
# Bayesian lag posterior
# --------------------------------------------------------------------------
def lag_posterior(frame: pd.DataFrame, dep: str, own: list, other: list, ctrl: list, p: int,
                  weights: np.ndarray | None = None, prior_none: float = 0.5) -> dict:
    """Posterior over 'no lead' and 'a lead at exactly lag k'.

    Models compared (all contain a constant, p own lags and the controls):
        M0   no term from the other series
        Mk   adds the other series at lag k only,  k = 1..L
    Marginal likelihoods use the BIC (Schwarz) approximation. Prior: 1/2 on M0
    and 1/2 spread evenly over the L lags, so the data start from even odds.
    With `weights` (1 / GARCH standard deviation) the likelihood is Gaussian
    with time-varying variance instead of constant variance.
    """
    base = ["const"] + own[:p] + ctrl
    yv = frame[dep].to_numpy()
    w = np.ones(len(yv)) if weights is None else np.asarray(weights, float)
    yw = yv * w
    n = len(yv)

    def bic(names):
        X = frame[names].to_numpy() * w[:, None]
        r = S.ols(yw, X)
        return n * math.log(max(r["ssr"], 1e-300) / n) + len(names) * math.log(n), r

    b0, _ = bic(base)
    rows = []
    for name in other:
        bk, r = bic(base + [name])
        rows.append(dict(lag=int(name.split("_l")[1]), bic=bk, coef=float(r["beta"][-1]), t=float(r["t"][-1])))
    tab = pd.DataFrame(rows)
    L = len(tab)
    logp = np.concatenate([[-0.5 * b0 + math.log(prior_none)], -0.5 * tab["bic"].to_numpy() + math.log((1 - prior_none) / L)])
    logp -= logp.max()
    post = np.exp(logp) / np.exp(logp).sum()
    tab["posterior"] = post[1:]
    p_lead = float(post[1:].sum())
    cond = post[1:] / p_lead if p_lead > 0 else np.full(L, np.nan)
    tab["given_lead"] = cond
    mode = int(tab.loc[tab["posterior"].idxmax(), "lag"])
    log_bf = float(np.log(np.mean(np.exp(-0.5 * (tab["bic"].to_numpy() - b0)))))
    order = np.argsort(-cond)
    cum = np.cumsum(cond[order])
    cred = sorted(int(v) for v in tab["lag"].to_numpy()[order[: int(np.searchsorted(cum, 0.90) + 1)]])
    return dict(p_lead=p_lead, p_none=float(post[0]), mode=mode, mode_prob=float(cond.max()),
                mean_lag=float((cond * tab["lag"]).sum()), credible_90=cred, log_bf=log_bf, table=tab, bic_none=b0)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------
def ljung_box(u: np.ndarray, m: int) -> tuple[float, float]:
    """Ljung-Box Q statistic for autocorrelation up to lag m, with its p-value."""
    u = np.asarray(u, float) - np.mean(u)
    n = len(u)
    den = float(u @ u)
    if den <= 0 or n <= m + 2:
        return np.nan, np.nan
    q = 0.0
    for k in range(1, m + 1):
        r = float(u[k:] @ u[:-k]) / den
        q += r * r / (n - k)
    q *= n * (n + 2)
    return q, float(sps.chi2.sf(q, m))


def fluctuation_test(signal: np.ndarray, resid: np.ndarray, index=None) -> dict:
    """Is the lead coefficient constant over the sample?

    Score-based fluctuation (CUSUM) test. Under a constant coefficient the
    partial sums of score_t = signal_t * residual_t behave like a Brownian
    bridge, so the largest excursion follows the Kolmogorov distribution. The
    date of the largest excursion is the estimated break date.
    """
    psi = np.asarray(signal, float) * np.asarray(resid, float)
    n = len(psi)
    psi = psi - psi.mean()
    L = S.nw_lags(n)
    lrv = float(psi @ psi) / n
    for lag in range(1, L + 1):
        lrv += 2 * (1 - lag / (L + 1.0)) * float(psi[lag:] @ psi[:-lag]) / n
    if lrv <= 0:
        return dict(stat=np.nan, p=np.nan, break_pos=None, break_date=None)
    path = np.cumsum(psi) / math.sqrt(n * lrv)
    k = int(np.argmax(np.abs(path)))
    stat = float(abs(path[k]))
    return dict(stat=stat, p=float(sps.kstwobign.sf(stat)), break_pos=k,
                break_date=index[k] if index is not None else None, path=path)


# --------------------------------------------------------------------------
# The result object
# --------------------------------------------------------------------------
def _fp(p):
    if p is None or not np.isfinite(p):
        return "   n/a"
    return "<0.001" if p < 0.001 else f"{p:6.3f}"


def _stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


@dataclass
class LeadLagResult:
    """Everything estimated by one fit. `summary()` prints the full report,
    `row()` gives one flat record for scans, `forecast` holds the next-period prediction."""
    x_name: str
    y_name: str
    spec: ModelSpec
    n: int
    start: object
    end: object
    p: int
    controls: list
    order: pd.DataFrame
    coef: pd.DataFrame
    sigma: np.ndarray
    resid: pd.DataFrame
    fit_stats: dict
    granger: dict
    instant: dict
    geweke: dict
    irf: dict
    posterior: dict
    volatility: dict
    stability: dict
    tvp: dict | None
    oos: dict | None
    diagnostics: dict
    forecast: dict
    verdict: dict = field(default_factory=dict)

    # ---- flat record ------------------------------------------------------
    def row(self) -> dict:
        g, iv, ge, po, vo, st, ir = (self.granger, self.instant, self.geweke, self.posterior,
                                      self.volatility, self.stability, self.irf)
        r = dict(x=self.x_name, y=self.y_name, n=self.n, start=str(pd.Timestamp(self.start).date()) if isinstance(self.start, pd.Timestamp) else str(self.start),
                 end=str(pd.Timestamp(self.end).date()) if isinstance(self.end, pd.Timestamp) else str(self.end),
                 var_order=self.p,
                 gx_p=g["xy"]["p_robust"], gx_wald=g["xy"]["wald"], gx_p_classic=g["xy"]["p"], gx_p_wls=g["xy"].get("p_wls", np.nan),
                 gy_p=g["yx"]["p_robust"], gy_wald=g["yx"]["wald"], gy_p_wls=g["yx"].get("p_wls", np.nan),
                 sum_beta=g["xy"]["sum_beta"], sum_beta_se=g["xy"]["sum_se"],
                 resid_corr=iv["rho"], instant_p=iv["p"],
                 f_xy=ge["f_xy"], f_yx=ge["f_yx"], f_inst=ge["f_inst"],
                 share_xy=ge["share_xy"], share_yx=ge["share_yx"], share_inst=ge["share_inst"],
                 irf_instant=ir["xy"]["instant"], irf_delayed_pure=ir["xy"]["delayed_pure"],
                 irf_delayed_lo=ir["xy"].get("delayed_pure_lo", np.nan), irf_delayed_hi=ir["xy"].get("delayed_pure_hi", np.nan),
                 irf_delayed_p=ir["xy"].get("delayed_pure_p", np.nan),
                 irf_delayed_share=ir["xy"]["delayed_share"], irf_mean_delay=ir["xy"]["mean_delay"],
                 irf_peak_lag=ir["xy"]["peak_lag"], irf_peak_lag_prob=ir["xy"].get("peak_lag_prob", np.nan),
                 rev_delayed_pure=ir["yx"]["delayed_pure"], rev_delayed_p=ir["yx"].get("delayed_pure_p", np.nan),
                 post_lead=po["xy"]["p_lead"], post_lag=po["xy"]["mode"], post_lag_prob=po["xy"]["mode_prob"],
                 post_rev=po["yx"]["p_lead"], post_rev_lag=po["yx"]["mode"],
                 r2_y=self.fit_stats["r2_y"], partial_r2=self.fit_stats["partial_r2_xy"],
                 garch_alpha=vo["y"]["alpha"] if vo.get("y") else np.nan, garch_beta=vo["y"]["beta"] if vo.get("y") else np.nan,
                 vol_lead_gamma=vo["xy"]["gamma"] if vo.get("xy") else np.nan, vol_lead_p=vo["xy"]["p"] if vo.get("xy") else np.nan,
                 vol_rev_p=vo["yx"]["p"] if vo.get("yx") else np.nan,
                 break_p=st["p"], break_date=str(pd.Timestamp(st["break_date"]).date()) if isinstance(st.get("break_date"), pd.Timestamp) else None,
                 lb_p=self.diagnostics["y"]["lb_p"], arch_p=self.diagnostics["y"]["arch_p"],
                 max_root=self.diagnostics["max_root"])
        if self.tvp:
            r.update(tvp_p=self.tvp["p_time_varying"], tvp_share_active=self.tvp["share_active"],
                     tvp_now=self.tvp["beta_now"], tvp_now_se=self.tvp["se_now"])
        if self.oos:
            r.update(oos_n=self.oos["n_oos"], oos_r2=self.oos["oos_r2_vs_control"], cw_p=self.oos["cw_p"],
                     hit_full=self.oos["hit_full"], hit_control=self.oos["hit_control"])
        r.update(fc_mean=self.forecast["mean"], fc_lead_part=self.forecast["lead_part"], fc_sd=self.forecast["sd"])
        r.update({k: v for k, v in self.verdict.items() if k not in ("reasons", "caution")})
        return r

    # ---- text report ------------------------------------------------------
    def summary(self) -> str:
        u = self.spec.unit
        g, iv, ge, po, vo, st, ir = (self.granger, self.instant, self.geweke, self.posterior,
                                      self.volatility, self.stability, self.irf)
        W = 92
        out = []

        def rule(c="="):
            out.append(c * W)

        def head(t):
            out.append("")
            out.append(t)
            rule("-")

        def date(d):
            return f"{d:%Y-%m-%d}" if isinstance(d, pd.Timestamp) else str(d)

        rule()
        out.append(f"LEAD-LAG MODEL    leader candidate x = {self.x_name}    follower candidate y = {self.y_name}")
        rule()
        out.append(f"Model: VARX({self.p}) with GARCH(1,1) errors      Sample: {date(self.start)} to {date(self.end)}      "
                   f"Observations: {self.n:,} {u}s")
        out.append(f"Controls (lagged one {u}): {', '.join(c[:-3] for c in self.controls) if self.controls else 'none'}")
        v = self.verdict
        head("1. VERDICT")
        out.append(f"   Direction        : {v['direction']}")
        out.append(f"   Evidence x leads y: {v['grade']}   ({v['checks_passed']} of {v['checks_total']} checks passed)")
        out.append(f"   Estimated lag    : {v['lag_text']}")
        out.append(f"   P(x leads y | data) = {po['xy']['p_lead']:.3f}      P(y leads x | data) = {po['yx']['p_lead']:.3f}")
        for line in v["reasons"]:
            out.append(f"     [{'x' if line[0] else ' '}] {line[1]}")
        if v.get("caution"):
            out.append(f"   CAUTION: {v['caution']}")

        head("2. LAG ORDER SELECTION (common sample, * = minimum)")
        o = self.order
        out.append(f"   {'lag':>4} {'AIC':>12} {'BIC':>12} {'HQ':>12}")
        for r in o.itertuples():
            marks = ["*" if getattr(r, c) == o[c].min() else " " for c in ("aic", "bic", "hq")]
            out.append(f"   {r.lag:>4} {r.aic:>11.5f}{marks[0]} {r.bic:>11.5f}{marks[1]} {r.hq:>11.5f}{marks[2]}")
        out.append(f"   Order used: {self.p} (chosen by {'fixed setting' if self.spec.fixed_lag else self.spec.ic.upper()})")

        for eq, title in (("y", f"3. EQUATION FOR y = {self.y_name}  (does x lead y?)"),
                          ("x", f"4. EQUATION FOR x = {self.x_name}  (does y lead x?)")):
            head(title)
            out.append(f"   {'term':<14} {'coef':>12} {'robust se':>12} {'t':>8} {'p':>8}")
            sub = self.coef[self.coef["equation"] == eq]
            for r in sub.itertuples():
                out.append(f"   {r.term:<14} {r.coef:>12.5f} {r.se:>12.5f} {r.t:>8.2f} {_fp(r.p):>8} {_stars(r.p)}")
            fs = self.fit_stats
            out.append(f"   R2 = {fs['r2_' + eq]:.4f}   adj. R2 = {fs['adj_r2_' + eq]:.4f}   residual s.d. = {fs['sd_' + eq]:.5f}   "
                       f"standard errors: Newey-West ({fs['hac_lags']} lags)")

        head("5. GRANGER CAUSALITY (does the past of one series improve the forecast of the other?)")
        out.append(f"   {'hypothesis':<26} {'F':>8} {'p (classic)':>12} {'Wald':>9} {'p (robust)':>11} {'p (vol-weighted)':>17}")
        for key, lab in (("xy", f"x -> y  ({self.x_name} leads)"), ("yx", f"y -> x  ({self.y_name} leads)")):
            q = g[key]
            out.append(f"   {lab[:26]:<26} {q['f']:>8.3f} {_fp(q['p']):>12} {q['wald']:>9.2f} {_fp(q['p_robust']):>11} {_fp(q.get('p_wls', np.nan)):>17} {_stars(q['p_robust'])}")
        out.append(f"   Sum of x-lag coefficients in the y equation: {g['xy']['sum_beta']:+.5f} (s.e. {g['xy']['sum_se']:.5f}, "
                   f"t = {g['xy']['sum_beta'] / g['xy']['sum_se'] if g['xy']['sum_se'] > 0 else np.nan:.2f})")
        out.append(f"   Same-{u} link: residual correlation = {iv['rho']:+.4f}, LR = {iv['lr']:.1f}, p = {_fp(iv['p']).strip()}")

        head("6. GEWEKE DECOMPOSITION OF LINEAR DEPENDENCE")
        out.append(f"   {'component':<34} {'measure F':>10} {'share':>8} {'implied partial R2':>19}")
        for lab, k in ((f"x leads y", "xy"), ("y leads x", "yx"), (f"same {u}", "inst")):
            out.append(f"   {lab:<34} {ge['f_' + k]:>10.5f} {100 * ge['share_' + k]:>7.1f}% {100 * (1 - math.exp(-ge['f_' + k])):>18.3f}%")
        out.append(f"   {'total':<34} {ge['f_total']:>10.5f} {100.0:>7.1f}%")

        head(f"7. IMPULSE RESPONSES (response to a 1-unit surprise; {int(100 * self.spec.ci)}% wild-bootstrap bands, "
             f"{self.spec.n_boot} replications)")
        for key, lab in (("xy", f"Response of y ({self.y_name}) to a surprise in x ({self.x_name})"),
                         ("yx", f"Response of x ({self.x_name}) to a surprise in y ({self.y_name})")):
            q = ir[key]
            out.append(f"   {lab}")
            out.append(f"   {'h':>4} {'total':>10} {'[low':>10} {'high]':>10}   {'pure lead':>10} {'[low':>10} {'high]':>10}")
            H = len(q["total"]) - 1
            for h in range(0, min(H, self.p + 5) + 1):
                band = lambda a, i: f"{q[a][i]:>10.5f}" if a in q else f"{'':>10}"  # noqa: E731
                out.append(f"   {h:>4} {q['total'][h]:>10.5f} {band('total_lo', h)} {band('total_hi', h)}   "
                           f"{q['pure'][h]:>10.5f} {band('pure_lo', h)} {band('pure_hi', h)}")
            ci = (f" [{q['delayed_pure_lo']:+.5f}, {q['delayed_pure_hi']:+.5f}], bootstrap p = {_fp(q['delayed_pure_p']).strip()}"
                  if "delayed_pure_lo" in q else "")
            out.append(f"     same-{u} response            : {q['instant']:+.5f}")
            out.append(f"     delayed response (pure lead): {q['delayed_pure']:+.5f}{ci}")
            out.append(f"     delayed share of all movement: {100 * q['delayed_share']:.1f}%     mean delay: {q['mean_delay']:.2f} {u}s")
            if "peak_lag_prob" in q:
                out.append(f"     largest delayed response at lag {q['peak_lag']} (chosen in {100 * q['peak_lag_prob']:.0f}% of bootstrap samples; "
                           f"90% set: {q['peak_lag_set']})")
            out.append("")
        out.pop()

        head("8. WHICH LAG? BAYESIAN POSTERIOR OVER SINGLE-LAG MODELS (prior: 50% no lead)")
        for key, lab in (("xy", f"x leads y"), ("yx", f"y leads x")):
            q = po[key]
            out.append(f"   {lab}:  P(lead) = {q['p_lead']:.3f}   P(no lead) = {q['p_none']:.3f}   log Bayes factor = {q['log_bf']:+.2f}   "
                       f"most likely lag = {q['mode']} ({100 * q['mode_prob']:.0f}% given a lead; 90% set {q['credible_90']})")
            t = q["table"]
            out.append("     lag        " + " ".join(f"{int(k):>7}" for k in t["lag"]))
            out.append("     posterior  " + " ".join(f"{v:>7.3f}" for v in t["posterior"]))
            out.append("     t-stat     " + " ".join(f"{v:>7.2f}" for v in t["t"]))

        head("9. VOLATILITY BLOCK: GARCH(1,1) ON EACH EQUATION'S RESIDUALS")
        if vo.get("y") is None and vo.get("x") is None:
            out.append("   Not estimated (too few observations or the optimiser did not converge).")
        else:
            out.append(f"   {'equation':<10} {'alpha':>8} {'(se)':>9} {'beta':>8} {'(se)':>9} {'persistence':>12} {'half-life':>10}")
            for eq in ("y", "x"):
                q = vo.get(eq)
                if q:
                    out.append(f"   {eq:<10} {q['alpha']:>8.4f} {'(' + format(q['se_alpha'], '.4f') + ')':>9} {q['beta']:>8.4f} "
                               f"{'(' + format(q['se_beta'], '.4f') + ')':>9} {q['persistence']:>12.4f} {q['half_life']:>9.1f}{u[0]}")
            for key, lab in (("xy", "x's turbulence raises y's variance next period"), ("yx", "y's turbulence raises x's variance next period")):
                q = vo.get(key)
                if q:
                    out.append(f"   Volatility lead, {lab}: gamma = {q['gamma']:.4f} (se {q['se_gamma']:.4f}), LR = {q['lr']:.2f}, "
                               f"p = {_fp(q['p']).strip()} {_stars(q['p'])}")

        head("10. IS THE LEAD STABLE OVER TIME?")
        bd = st.get("break_date")
        out.append(f"   Fluctuation test of a constant lead: statistic = {st['stat']:.3f}, p = {_fp(st['p']).strip()}"
                   + (f"   (largest shift around {date(bd)})" if bd is not None and np.isfinite(st["p"]) and st["p"] < 0.10 else ""))
        if "mult_before" in st and np.isfinite(st["p"]) and st["p"] < 0.10:
            out.append(f"   Lead multiplier before that date: {st['mult_before']:+.2f}   after: {st['mult_after']:+.2f}   (1.00 = full-sample average)")
        if self.tvp:
            t = self.tvp
            out.append(f"   Time-varying lead (Kalman): state-noise ratio q = {t['q_std']:.2e}, LR test of a constant lead = {t['lr']:.2f}, "
                       f"p = {_fp(t['p_time_varying']).strip()}")
            out.append(f"   Multiplier ranged from {t['beta_min']:+.2f} to {t['beta_max']:+.2f}; credibly positive {100 * t['share_active']:.0f}% of the time, "
                       f"credibly reversed {100 * t['share_reversed']:.0f}%")
            out.append(f"   Latest filtered multiplier: {t['beta_now']:+.2f} (s.e. {t['se_now']:.2f})")

        head("11. OUT-OF-SAMPLE FORECAST EVALUATION (expanding window)")
        if self.oos:
            q = self.oos
            out.append(f"   Forecasts made: {q['n_oos']:,}    OOS R2 vs model without x: {100 * q['oos_r2_vs_control']:+.3f}%    "
                       f"OOS R2 vs historical mean: {100 * q['oos_r2_vs_mean']:+.3f}%")
            out.append(f"   Clark-West test that x improves the forecast: statistic = {q['cw']:.2f}, p = {_fp(q['cw_p']).strip()}    "
                       f"direction hit rate: {100 * q['hit_full']:.1f}% (without x: {100 * q['hit_control']:.1f}%)")
        else:
            out.append("   Not run (too few observations or switched off).")

        head("12. RESIDUAL DIAGNOSTICS")
        d = self.diagnostics
        out.append(f"   {'equation':<10} {'autocorr. p':>12} {'ARCH p':>10} {'ARCH p after GARCH':>20} {'skew':>8} {'kurtosis':>9} {'normality p':>12}")
        for eq in ("y", "x"):
            q = d[eq]
            out.append(f"   {eq:<10} {_fp(q['lb_p']):>12} {_fp(q['arch_p']):>10} {_fp(q.get('arch_p_std', np.nan)):>20} {q['skew']:>8.2f} "
                       f"{q['kurt']:>9.2f} {_fp(q['jb_p']):>12}")
        out.append(f"   Largest root of the VAR: {d['max_root']:.3f} ({'stable' if d['max_root'] < 1 else 'NOT stable'}; must be below 1)")

        head(f"13. NEXT-{u.upper()} FORECAST FOR y")
        f = self.forecast
        out.append(f"   Expected value: {f['mean']:+.5f}   of which from lagged x: {f['lead_part']:+.5f}   "
                   f"forecast s.d.: {f['sd']:.5f}   {int(100 * self.spec.ci)}% interval: [{f['lo']:+.5f}, {f['hi']:+.5f}]")
        rule()
        out.append("Significance: *** 1%, ** 5%, * 10%. A positive lag always means x moved first. Statistical evidence of a lead")
        out.append("is not evidence of a tradable strategy: no costs are modelled.")
        return "\n".join(out)

    def __str__(self):
        return self.summary()


# --------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------
SMALL_SAMPLE = 500  # fits with fewer observations carry a caution in every report

def make_verdict(res: "LeadLagResult", p_forward=None, p_reverse=None, alpha=0.05, label="p") -> dict:
    """Combine the model's evidence into a direction and a grade.

    p_forward / p_reverse default to the model's own robust Granger p-values;
    a scan passes false-discovery-adjusted q-values instead (with a larger alpha).
    """
    g, po, ir = res.granger, res.posterior, res.irf
    pf = g["xy"]["p_robust"] if p_forward is None else p_forward
    pr = g["yx"]["p_robust"] if p_reverse is None else p_reverse
    fwd, rev = bool(np.isfinite(pf) and pf < alpha), bool(np.isfinite(pr) and pr < alpha)
    inst = bool(np.isfinite(res.instant["p"]) and res.instant["p"] < 0.05)
    u = res.spec.unit
    if fwd and rev:
        direction = f"Feedback: {res.x_name} and {res.y_name} each lead the other"
        code = "feedback"
    elif fwd:
        direction = f"{res.x_name} leads {res.y_name}"
        code = "x_leads"
    elif rev:
        direction = f"{res.y_name} leads {res.x_name}"
        code = "y_leads"
    elif inst:
        direction = f"Same-{u} co-movement only: neither series leads"
        code = "contemporaneous"
    else:
        direction = "No relationship detected"
        code = "none"
    q = ir["xy"]
    has_boot = "delayed_pure_p" in q
    c_irf = bool(has_boot and q["delayed_pure_p"] < 0.05)
    c_bayes = bool(po["xy"]["p_lead"] >= 0.5)
    c_oos = bool(res.oos is not None and res.oos["oos_r2_vs_control"] > 0)
    c_stable = bool(np.isfinite(res.stability["p"]) and res.stability["p"] >= 0.05)
    reasons = [
        (fwd, f"Granger test: lags of x enter the y equation (robust {label} = {_fp(pf).strip()}, threshold {alpha:g})"),
        (c_irf, ("Impulse response: the delayed response of y to x-specific news differs from zero "
                 f"(bootstrap p = {_fp(q['delayed_pure_p']).strip()})") if has_boot else "Impulse response: bootstrap not run"),
        (c_bayes, f"Lag posterior: the data favour a lead over no lead (P = {po['xy']['p_lead']:.3f})"),
        (c_oos, ("Out of sample: adding x lowered the forecast error "
                 f"(OOS R2 = {100 * res.oos['oos_r2_vs_control']:+.3f}%)") if res.oos else "Out of sample: not run"),
        (c_stable, f"Stability: no break in the lead coefficient (fluctuation p = {_fp(res.stability['p']).strip()})"),
    ]
    support = int(c_irf) + int(c_bayes) + int(c_oos) + int(c_stable)
    if fwd and support >= 3:
        grade = "Strong"
    elif fwd and support == 2:
        grade = "Moderate"
    elif fwd or (c_irf and c_bayes):
        grade = "Tentative"
    else:
        grade = "Not detected"
    if grade == "Not detected":
        lag_text = "no lead detected"
    elif po["xy"]["p_lead"] < 0.5:
        lag_text = (f"not pinned down: the lag posterior favours no lead (P(lead) = {po['xy']['p_lead']:.2f}), so the lead is "
                    f"spread thinly over several lags; largest impulse response at lag {q['peak_lag']}")
    else:
        lag_text = (f"{po['xy']['mode']} {u}(s) (posterior {100 * po['xy']['mode_prob']:.0f}% given a lead; "
                    f"90% set {po['xy']['credible_90']}); largest impulse response at lag {q['peak_lag']}")
    caution = ""
    if res.n < SMALL_SAMPLE:
        caution = (f"Small sample: {res.n} {u}s. With this few observations a 5% test still produces false leads about one time in "
                   "twenty per pair, and lag and stability tests have little power. Treat any detection as a candidate to re-test "
                   "at a higher frequency, not a finding.")
    return dict(direction=direction, direction_code=code, grade=grade, checks_passed=int(fwd) + support, checks_total=5,
                small_sample=int(res.n < SMALL_SAMPLE), caution=caution,
                check_granger=int(fwd), check_irf=int(c_irf), check_bayes=int(c_bayes), check_oos=int(c_oos),
                check_stable=int(c_stable), lag=int(po["xy"]["mode"]), lag_text=lag_text, reasons=reasons)


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------
def _bootstrap(X, ux, uy, bx, by, p, horizon, n_boot, seed, restricted_idx=None, chunk=200):
    """Fixed-design wild bootstrap (Goncalves and Kilian, 2004).

    Each replication multiplies both equations' residuals at date t by the same
    random sign, which keeps their same-period correlation and their volatility
    pattern, rebuilds the two dependent variables on the original regressors,
    and re-estimates the system.
    """
    rng = np.random.default_rng(seed)
    n = len(ux)
    proj = np.linalg.pinv(X.T @ X) @ X.T
    paths = {k: [] for k in ("xy_total", "xy_pure", "yx_total", "yx_pure")}
    for start in range(0, n_boot, chunk):
        b = min(chunk, n_boot - start)
        eta = rng.integers(0, 2, size=(n, b)) * 2.0 - 1.0
        wx, wy = ux[:, None] * eta, uy[:, None] * eta
        dx, dy = proj @ wx, proj @ wy
        ex, ey = wx - X @ dx, wy - X @ dy
        sig = np.empty((b, 2, 2))
        sig[:, 0, 0] = (ex * ex).mean(0)
        sig[:, 1, 1] = (ey * ey).mean(0)
        sig[:, 0, 1] = sig[:, 1, 0] = (ex * ey).mean(0)
        A = _var_matrices((bx[:, None] + dx).T, (by[:, None] + dy).T, p)
        r = responses(A, sig, horizon)
        for k in paths:
            paths[k].append(r[k])
    return {k: np.concatenate(v, axis=0) for k, v in paths.items()}


def _irf_block(point: dict, boot: dict | None, key: str, ci: float) -> dict:
    total, pure = point[f"{key}_total"], point[f"{key}_pure"]
    st = response_stats(total, pure)
    out = dict(total=total, pure=pure, **{k: (int(v) if k == "peak_lag" else float(v)) for k, v in st.items()})
    if boot is not None:
        lo, hi = 100 * (1 - ci) / 2, 100 * (1 + ci) / 2
        bt, bp = boot[f"{key}_total"], boot[f"{key}_pure"]
        out["total_lo"], out["total_hi"] = np.percentile(bt, [lo, hi], axis=0)
        out["pure_lo"], out["pure_hi"] = np.percentile(bp, [lo, hi], axis=0)
        out["cum_total_lo"], out["cum_total_hi"] = np.percentile(np.cumsum(bt, -1), [lo, hi], axis=0)
        out["cum_pure_lo"], out["cum_pure_hi"] = np.percentile(np.cumsum(bp, -1), [lo, hi], axis=0)
        bs = response_stats(bt, bp)
        d = bs["delayed_pure"]
        out["delayed_pure_lo"], out["delayed_pure_hi"] = (float(v) for v in np.percentile(d, [lo, hi]))
        # bootstrap p-value from the standardised statistic (smoother than counting sign changes)
        sd = float(d.std(ddof=1))
        out["delayed_pure_se"] = sd
        out["delayed_pure_p"] = float(2 * sps.norm.sf(abs(st["delayed_pure"]) / sd)) if sd > 0 else np.nan
        out["delayed_total_lo"], out["delayed_total_hi"] = (float(v) for v in np.percentile(bs["delayed_total"], [lo, hi]))
        out["mean_delay_lo"], out["mean_delay_hi"] = (float(v) for v in np.nanpercentile(bs["mean_delay"], [lo, hi]))
        counts = np.bincount(bs["peak_lag"], minlength=total.shape[-1])[1:]
        prob = counts / counts.sum()
        out["peak_lag_dist"] = prob
        out["peak_lag_prob"] = float(prob[out["peak_lag"] - 1])
        order = np.argsort(-prob)
        cum = np.cumsum(prob[order])
        out["peak_lag_set"] = sorted(int(v) + 1 for v in order[: int(np.searchsorted(cum, 0.90) + 1)])
    return out


def _diag(u, z, m):
    lb, lb_p = ljung_box(u, m)
    arch, arch_p = ljung_box(u * u, m)
    jb = sps.jarque_bera(u)
    out = dict(lb=lb, lb_p=lb_p, arch=arch, arch_p=arch_p, skew=float(sps.skew(u)), kurt=float(sps.kurtosis(u, fisher=False)),
               jb=float(jb[0]), jb_p=float(jb[1]))
    if z is not None:
        out["arch_std"], out["arch_p_std"] = ljung_box(z * z, m)
    return out


def fit(x: pd.Series, y: pd.Series, controls: pd.DataFrame | None = None, spec: ModelSpec | None = None,
        x_name: str | None = None, y_name: str | None = None) -> LeadLagResult:
    """Estimate the lead-lag model for one ordered pair (x = candidate leader)."""
    spec = spec or ModelSpec()
    x_name = x_name or str(x.name or "x")
    y_name = y_name or str(y.name or "y")
    if controls is not None:
        keep = [c for c in controls.columns if c not in (x.name, y.name, x_name, y_name)]
        controls = controls[keep] if keep else None
    m_ctrl = 0 if controls is None else controls.shape[1]

    # ---- lag order ---------------------------------------------------------
    L = int(spec.fixed_lag or spec.max_lag)
    while True:
        frame_l, ylags, xlags, ctrl = build_system(x, y, controls, L)
        if len(frame_l) >= max(60, 8 * (2 * L + m_ctrl + 1)) or L == 1:
            break
        L -= 1
    if len(frame_l) < max(40, 6 * (3 + m_ctrl)):
        raise ValueError(f"too few overlapping observations ({len(frame_l)}) to fit the model")
    order = order_table(frame_l, ylags, xlags, ctrl, L)
    if spec.fixed_lag:
        p = min(int(spec.fixed_lag), L)
    else:
        p = int(order.loc[order[spec.ic].idxmin(), "lag"])
    frame, ylags_p, xlags_p, ctrl = build_system(x, y, controls, p)
    names = ["const"] + ylags_p + xlags_p + ctrl
    X = frame[names].to_numpy()
    n, k = X.shape
    yv, xv = frame["y"].to_numpy(), frame["x"].to_numpy()
    hl = S.nw_lags(n)
    ry, rx = S.ols(yv, X, hac_lags=hl), S.ols(xv, X, hac_lags=hl)
    ry0, rx0 = S.ols(yv, X), S.ols(xv, X)
    uy, ux = ry["resid"], rx["resid"]
    iy = [names.index(c) for c in ylags_p]
    ix = [names.index(c) for c in xlags_p]
    base_y = [i for i in range(k) if i not in ix]   # y equation without x lags
    base_x = [i for i in range(k) if i not in iy]   # x equation without y lags
    ry_r, rx_r = S.ols(yv, X[:, base_y]), S.ols(xv, X[:, base_x])

    coef = pd.concat([
        pd.DataFrame(dict(equation="y", term=names, coef=ry["beta"], se=ry["se"], t=ry["t"], p=ry["p"])),
        pd.DataFrame(dict(equation="x", term=names, coef=rx["beta"], se=rx["se"], t=rx["t"], p=rx["p"])),
    ], ignore_index=True)

    # ---- Granger causality -------------------------------------------------
    def granger_block(res_h, res_u, res_r, idx):
        w, pw = S.wald(res_h, idx)
        q = len(idx)
        dof = n - k
        f = ((res_r["ssr"] - res_u["ssr"]) / q) / (res_u["ssr"] / dof)
        ones = np.zeros(k)
        ones[idx] = 1.0
        return dict(wald=w, p_robust=pw, f=float(f), p=float(sps.f.sf(f, q, dof)), df=q,
                    coef=res_h["beta"][idx], t=res_h["t"][idx], sum_beta=float(res_h["beta"][idx].sum()),
                    sum_se=float(math.sqrt(max(ones @ res_h["cov"] @ ones, 0))))

    granger = dict(xy=granger_block(ry, ry0, ry_r, ix), yx=granger_block(rx, rx0, rx_r, iy))

    # ---- residual covariance, same-period link, Geweke measures -------------
    sigma = np.array([[ux @ ux, ux @ uy], [ux @ uy, uy @ uy]]) / n
    rho = float(sigma[0, 1] / math.sqrt(sigma[0, 0] * sigma[1, 1]))
    f_inst = -math.log(max(1 - rho * rho, 1e-300))
    instant = dict(rho=rho, lr=n * f_inst, p=float(sps.chi2.sf(n * f_inst, 1)),
                   beta=float(sigma[0, 1] / sigma[0, 0]))
    f_xy = math.log(ry_r["ssr"] / ry0["ssr"])
    f_yx = math.log(rx_r["ssr"] / rx0["ssr"])
    tot = f_xy + f_yx + f_inst
    geweke = dict(f_xy=f_xy, f_yx=f_yx, f_inst=f_inst, f_total=tot,
                  share_xy=f_xy / tot if tot > 0 else np.nan, share_yx=f_yx / tot if tot > 0 else np.nan,
                  share_inst=f_inst / tot if tot > 0 else np.nan,
                  p_xy=float(sps.chi2.sf(n * f_xy, p)), p_yx=float(sps.chi2.sf(n * f_yx, p)))
    fit_stats = dict(r2_y=ry["r2"], adj_r2_y=ry["adj_r2"], r2_x=rx["r2"], adj_r2_x=rx["adj_r2"],
                     sd_y=math.sqrt(sigma[1, 1]), sd_x=math.sqrt(sigma[0, 0]), hac_lags=hl, k=k,
                     partial_r2_xy=1 - ry0["ssr"] / ry_r["ssr"], partial_r2_yx=1 - rx0["ssr"] / rx_r["ssr"],
                     loglik=-0.5 * n * (2 * math.log(2 * math.pi) + math.log(max(np.linalg.det(sigma), 1e-300)) + 2))

    # ---- volatility block --------------------------------------------------
    vol = dict(y=None, x=None, xy=None, yx=None)
    hy = hx = None
    if spec.garch and n >= 250:
        vol["y"], vol["x"] = fit_garch(uy), fit_garch(ux)
        if vol["y"]:
            hy = vol["y"]["h"]
            vol["xy"] = garch_x_test(uy, ux, vol["y"])
            wy = 1 / np.sqrt(hy)
            rw = S.ols(yv * wy, X * wy[:, None], hac_lags=0)
            granger["xy"]["wald_wls"], granger["xy"]["p_wls"] = S.wald(rw, ix)
            granger["xy"]["sum_beta_wls"] = float(rw["beta"][ix].sum())
        if vol["x"]:
            hx = vol["x"]["h"]
            vol["yx"] = garch_x_test(ux, uy, vol["x"])
            wx = 1 / np.sqrt(hx)
            rw = S.ols(xv * wx, X * wx[:, None], hac_lags=0)
            granger["yx"]["wald_wls"], granger["yx"]["p_wls"] = S.wald(rw, iy)

    # ---- impulse responses -------------------------------------------------
    H = int(spec.horizon or (p + 10))
    A = _var_matrices(rx["beta"], ry["beta"], p)
    point = responses(A, sigma, H)
    boot = _bootstrap(X, ux, uy, rx["beta"], ry["beta"], p, H, spec.n_boot, spec.seed) if spec.n_boot > 0 else None
    irf = dict(xy=_irf_block(point, boot, "xy", spec.ci), yx=_irf_block(point, boot, "yx", spec.ci), horizon=H)

    # ---- lag posterior -----------------------------------------------------
    def wts(h):
        if h is None:
            return None
        s = pd.Series(1 / np.sqrt(h), index=frame.index).reindex(frame_l.index)
        return s.fillna(s.mean()).to_numpy()

    p_own = min(p, L)
    posterior = dict(xy=lag_posterior(frame_l, "y", ylags, xlags, ctrl, p_own, wts(hy)),
                     yx=lag_posterior(frame_l, "x", xlags, ylags, ctrl, p_own, wts(hx)))

    # ---- stability and time variation --------------------------------------
    signal = X[:, ix] @ ry["beta"][ix]
    stability = fluctuation_test(signal, uy, frame.index)
    stability.pop("path", None)
    q_base = X[:, base_y]
    proj_q = np.linalg.pinv(q_base.T @ q_base) @ q_base.T
    s_til = signal - q_base @ (proj_q @ signal)
    y_til = yv - q_base @ (proj_q @ yv)
    bp = stability.get("break_pos")
    if bp is not None and 30 < bp < n - 30:
        d1, d2 = float(s_til[:bp] @ s_til[:bp]), float(s_til[bp:] @ s_til[bp:])
        if d1 > 0 and d2 > 0:
            stability["mult_before"] = float(s_til[:bp] @ y_til[:bp]) / d1
            stability["mult_after"] = float(s_til[bp:] @ y_til[bp:]) / d2
    tvp = None
    if spec.tvp:
        tvp = tvp_lead(y_til, s_til, hy, frame.index, spec.tvp_block)

    # ---- out-of-sample -----------------------------------------------------
    oos = None
    if spec.oos:
        mt = spec.min_train or max(60, int(0.4 * n))
        rf = spec.refit or max(1, n // 300)
        oos = S.walk_forward(y, x, p, controls, p, mt, rf)
        if oos:
            oos.pop("series", None)

    # ---- diagnostics -------------------------------------------------------
    m = max(2, min(10, n // 5))
    comp = np.zeros((2 * p, 2 * p))
    comp[:2, :] = np.concatenate([A[i] for i in range(p)], axis=1)
    if p > 1:
        comp[2:, :-2] = np.eye(2 * (p - 1))
    diagnostics = dict(y=_diag(uy, vol["y"]["z"] if vol["y"] else None, m),
                       x=_diag(ux, vol["x"]["z"] if vol["x"] else None, m),
                       max_root=float(np.abs(np.linalg.eigvals(comp)).max()), lb_lags=m)

    # ---- next-period forecast ----------------------------------------------
    df = pd.concat([x.rename("x"), y.rename("y")], axis=1).astype(float)
    last = df.dropna(how="all").index[-1]
    dfz = df.loc[:last].fillna(0.0)
    row = [1.0] + [float(dfz["y"].iloc[-j]) for j in range(1, p + 1)] + [float(dfz["x"].iloc[-j]) for j in range(1, p + 1)]
    if controls is not None:
        cz = controls.reindex(df.index).loc[:last].ffill()
        row += [float(cz[c[:-3]].iloc[-1]) if np.isfinite(cz[c[:-3]].iloc[-1]) else 0.0 for c in ctrl]
    row = np.asarray(row)
    mean = float(row @ ry["beta"])
    lead_part = float(row[ix] @ ry["beta"][ix])
    if vol["y"]:
        gy = vol["y"]
        sd = math.sqrt(gy["omega"] + gy["alpha"] * uy[-1] ** 2 + gy["beta"] * gy["h"][-1])
    else:
        sd = math.sqrt(sigma[1, 1])
    zc = float(sps.norm.ppf(0.5 + spec.ci / 2))
    forecast = dict(mean=mean, lead_part=lead_part, sd=sd, lo=mean - zc * sd, hi=mean + zc * sd, as_of=last)

    res = LeadLagResult(x_name=x_name, y_name=y_name, spec=spec, n=n, start=frame.index[0], end=frame.index[-1], p=p,
                        controls=ctrl, order=order, coef=coef, sigma=sigma,
                        resid=pd.DataFrame(dict(x=ux, y=uy), index=frame.index), fit_stats=fit_stats, granger=granger,
                        instant=instant, geweke=geweke, irf=irf, posterior=posterior, volatility=vol,
                        stability=stability, tvp=tvp, oos=oos, diagnostics=diagnostics, forecast=forecast)
    res.verdict = make_verdict(res)
    return res
