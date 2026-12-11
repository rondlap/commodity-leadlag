# The lead-lag model: specification

This document specifies the statistical model in `leadlag/model.py` and its supporting modules. Notation: x is the candidate
leader, y the candidate follower, both stationary returns; w holds the control variables; one time step is a "period" (day, week
or month). A positive lag always means x moved first.

## 1. Model

**Mean equations (VARX(p)).**

```
x_t = c_x + Σ_{i=1..p} a_i x_{t-i} + Σ_{i=1..p} b_i y_{t-i} + g_x' w_{t-1} + u_{x,t}
y_t = c_y + Σ_{i=1..p} d_i x_{t-i} + Σ_{i=1..p} f_i y_{t-i} + g_y' w_{t-1} + u_{y,t}
```

In matrix form, with z_t = (x_t, y_t)': `z_t = c + Σ A_i z_{t-i} + G w_{t-1} + u_t`, where `A_i = [[a_i, b_i], [d_i, f_i]]`.

**Errors.** `E[u_t | past] = 0`, `Var(u_t | past) = Σ_t`. Each diagonal element follows GARCH(1,1):
`h_t = ω + α u²_{t-1} + β h_{t-1}`. The unconditional covariance is Σ with same-period correlation ρ.

**The three hypotheses the model separates.**

| Statement | Restriction |
|---|---|
| x leads y | d_1 = ... = d_p = 0 is false |
| y leads x | b_1 = ... = b_p = 0 is false |
| same-period link | ρ ≠ 0 |

**Data conventions.** A futures return on a flagged roll day is missing. When it is needed as a lag it is treated as zero (no
signal); when it would be the dependent variable the row is dropped. Controls enter lagged one period, so every regressor was
known before the return it predicts. A control that is the same series as x or y is removed.

## 2. Estimation

1. **Lag order.** For p = 1..p_max the system is fitted on one common sample and `AIC = ln|Σ̂| + 2K/n`, `BIC = ln|Σ̂| + K ln n / n`,
   `HQ = ln|Σ̂| + 2K ln ln n / n` are computed (K = total number of coefficients). The default is the AIC choice; `ModelSpec.ic`
   changes it and `fixed_lag` overrides it.
2. **Coefficients.** Both equations have the same regressors, so equation-by-equation least squares is the Gaussian maximum
   likelihood estimator of the system. Standard errors are Newey-West with `floor(4 (n/100)^(2/9))` lags.
3. **Volatility.** GARCH(1,1) is fitted to each equation's residuals by Gaussian quasi-maximum likelihood (SLSQP, four starting
   points, α + β < 1 imposed). Standard errors are Bollerslev-Wooldridge sandwich errors from numerical derivatives.

## 3. Inference on the lead

**Granger tests.** For each direction: the classical F-test, the Newey-West Wald test (χ²(p), the headline "robust p"), and a
volatility-weighted version in which each row is divided by the GARCH standard deviation (feasible GLS, White errors).

**Geweke (1982) measures.**

```
F(x→y) = ln[ σ²(y | own past, controls) / σ²(y | own past, x past, controls) ]
F(y→x) = the same with the roles swapped
F(x·y) = −ln(1 − ρ²)
F(x,y) = F(x→y) + F(y→x) + F(x·y)
```

The shares F/F(x,y) split the total linear dependence into "x leads", "y leads" and "same period". `1 − exp(−F)` is the implied
partial R².

**Impulse responses.** With Ψ_0 = I and `Ψ_h = Σ_{i=1..min(h,p)} Ψ_{h−i} A_i`:

- *Total response* of y to a 1-unit surprise in x: `[Ψ_h Σ]_{yx} / Σ_xx` (generalised impulse response, Pesaran and Shin 1998).
  At h = 0 this is the same-period regression slope.
- *Pure lead response*: `[Ψ_h]_{yx}`. The surprise is the part of x's move that y did not share in the same period, so y starts
  at zero and everything after is information not yet priced. Its sum over h ≥ 1 is the "delayed response (pure lead)".

Summaries: same-period response, delayed response, delayed share `Σ_{h≥1}|total_h| / Σ_{h≥0}|total_h|`, mean delay
`Σ h |total_h| / Σ |total_h|`, and the lag of the largest pure response.

**Confidence bands: fixed-design wild bootstrap** (Gonçalves and Kilian 2004). In each replication both residuals at date t are
multiplied by the same random sign η_t = ±1, the dependent variables are rebuilt on the original regressors, and the system is
re-estimated. This preserves heteroskedasticity and the same-period correlation. Bands are percentile intervals; the p-value for
the delayed response uses the bootstrap standard error.

**Lag posterior.** In the y equation, M_0 (no x term) is compared with M_k (x enters at lag k only), k = 1..L, each with p own
lags and the controls. With prior P(M_0) = 1/2 and P(M_k) = 1/(2L) and the Schwarz approximation to the marginal likelihood,
`P(M_k | data) ∝ P(M_k) exp(−BIC_k / 2)`. When the GARCH block is available the likelihood is evaluated on volatility-weighted
data. Reported: P(lead) = 1 − P(M_0 | data), the posterior over k, its mode, and a 90% credible set.

## 4. Volatility lead

GARCH-X: `h^y_t = ω + α u²_{y,t−1} + β h^y_{t−1} + γ u²_{x,t−1}`. H_0: γ = 0 against γ > 0. The headline p-value is the one-sided
robust z-test of γ; the likelihood-ratio statistic (50:50 mixture of χ²(0) and χ²(1)) is also stored but over-rejects with
fat-tailed shocks.

## 5. Time variation

**Fluctuation test.** With `s_t = Σ d̂_k x_{t−k}` (the fitted lead term) and û the y-equation residual,
`W_n(r) = (σ̂ √n)^{-1} Σ_{t ≤ rn} s_t û_t` converges to a Brownian bridge under a constant lead; σ̂² is a Newey-West long-run
variance. `sup |W_n|` is compared with the Kolmogorov distribution and its location is the break-date estimate.

**Kalman-filtered lead.** After partialling the own lags and controls out of y and s (Frisch-Waugh):

```
ỹ_t = β_t s̃_t + e_t,     e_t ~ N(0, σ² h_t)
β_t = β_{t−1} + η_t,      η_t ~ N(0, σ² q)
```

β_t is a multiplier of the full-sample lead pattern (1 = average strength, 0 = off). σ² is concentrated out, q is estimated by
maximum likelihood, and the Rauch-Tung-Striebel smoother gives β_t with a band. The likelihood-ratio test of q = 0 tests a
constant lead (boundary case: 50:50 χ² mixture). For daily data β is held fixed within 5-day blocks, an exact filter for that
model.

## 6. Forecast evaluation and diagnostics

- Expanding-window forecasts of y with and without the x lags; out-of-sample R² and the Clark-West (2007) test.
- Ljung-Box tests on residuals and squared residuals (before and after GARCH), skewness, kurtosis, Jarque-Bera, and the largest
  root of the VAR companion matrix.
- One-step-ahead forecast of y with its GARCH standard deviation and the part contributed by lagged x.

## 7. Verdict

| Check | Passes when |
|---|---|
| 1 Granger | robust p < 0.05 (single pair) or Benjamini-Hochberg q < 0.10 (scan) |
| 2 Impulse response | bootstrap p of the delayed pure-lead response < 0.05 |
| 3 Lag posterior | P(lead) ≥ 0.5 |
| 4 Out of sample | OOS R² against the model without x > 0 |
| 5 Stability | fluctuation-test p ≥ 0.05 |

Strong = check 1 and at least three of 2-5; Moderate = check 1 and two; Tentative = check 1 alone or with one, or checks 2 and 3
without 1; otherwise Not detected. Direction uses the Granger tests both ways: x leads, y leads, feedback, same-period only, none.

## 8. Model-free cross-checks (`leadlag/robust.py`)

- **Surrogate cross-correlation test.** Both series are pre-whitened with an AR(p) (BIC). The largest |cross-correlation| on each
  side of zero is compared with its distribution under random sign flips of x; the maximum over lags is taken inside every
  surrogate, giving a family-wise p-value.
- **Coherence and phase.** Welch cross-spectrum; band coherence with its 5% level and the phase converted to a lead in periods.

## 9. Network (`leadlag/network.py`)

For every ordered pair of series, F(i→j) and a robust Granger p-value from the y-equation (BIC lag order, lagged controls);
Benjamini-Hochberg across all edges; net lead of i = Σ_j F(i→j) − Σ_j F(j→i).

## 10. Validation

`python -m leadlag.selftest` checks the VAR coefficients, moving-average matrices and residual covariance against statsmodels,
and checks every component on simulated data with a known answer. The scan stores a planted-lag Monte Carlo of the three
detection rules (`model_mc`), shown in the app under Lead-lag model → All pairs.

## 11. Limits

- Linear in means. Leads that exist only for extreme moves are visible only in the volatility block.
- Futures settle 1.5-2.5 hours before the equity close, which biases daily results toward "sector leads".
- The bootstrap p-value and the posterior answer different questions and can disagree for a lead spread over many lags.
- The Kalman multiplier uses a fitted lead pattern from the same sample, so its band understates uncertainty for weak leads.
- No transaction costs: evidence of a lead is not evidence of a tradable strategy.

## References

Clark and West (2007), J. Econometrics 138. Geweke (1982), JASA 77. Gonçalves and Kilian (2004), J. Econometrics 123.
Granger (1969), Econometrica 37. Haugh (1976), JASA 71. Newey and West (1987), Econometrica 55. Pesaran and Shin (1998),
Economics Letters 58. Bollerslev (1986), J. Econometrics 31. Bollerslev and Wooldridge (1992), Econometric Reviews 11.
