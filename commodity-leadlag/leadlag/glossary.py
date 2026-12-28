"""Formula library and plain-English explanations.

Each entry has:
    title     the proper name of the statistic or method
    plain     what it is, without jargon
    formula   LaTeX (optional)
    read      how to interpret a value; may contain {placeholders} that the app
              fills with the numbers currently on screen
    caution   the most common way to misread it (optional)
"""

G = {
    # ---------------- data ----------------
    "log_return": dict(
        title="Log return", group="Data",
        plain="The percentage change in a price from one period to the next, measured on a log scale so that returns add up across days.",
        formula=r"r_t = \ln\!\left(\frac{P_t}{P_{t-1}}\right)",
        read="A value of 0.01 is roughly a 1% rise. Weekly and monthly returns in this platform are the sum of the daily log returns inside the week or month.",
    ),
    "excess_return": dict(
        title="Sector return minus the S&P 500", group="Data",
        plain="How much the sector beat or trailed the overall market that day. It removes moves that every sector shared.",
        formula=r"r^{ex}_{t} = r^{sector}_{t} - r^{S\&P}_{t}",
        read="Use this target to ask whether a commodity moves this sector specifically, rather than the whole stock market.",
    ),
    "stationarity": dict(
        title="Stationarity (ADF and KPSS tests)", group="Data",
        plain="A series is stationary when its average and its variability stay roughly constant over time. Prices wander and are not stationary; returns usually are. Correlations and regressions on non-stationary series can look strong by accident, which is why every method here runs on returns.",
        formula=r"\text{ADF: } \Delta y_t = \alpha + \gamma\, y_{t-1} + \sum_{i=1}^{p}\delta_i \Delta y_{t-i} + \varepsilon_t,\quad H_0:\gamma = 0",
        read="ADF's starting assumption is 'not stationary', so a small ADF p-value (under 0.05) is evidence FOR stationarity. KPSS starts from the opposite assumption, so a small KPSS p-value is evidence AGAINST it. The two agreeing is the convincing case.",
        caution="KPSS reports p-values only between 0.01 and 0.10; values at those edges mean 'at most 0.01' or 'at least 0.10'. Daily returns often fail KPSS because their volatility changes over time, not because they trend.",
    ),
    "roll": dict(
        title="Futures contract roll", group="Data",
        plain="A futures contract expires, so a continuous price history is stitched together from one contract after another. On the day the series switches contracts, the 'return' compares two different contracts and includes the price gap between them, which is not news.",
        formula=r"r^{roll}_t = \ln\!\left(\frac{F^{new}_t}{F^{old}_{t-1}}\right) = \underbrace{\ln\!\left(\frac{F^{new}_t}{F^{new}_{t-1}}\right)}_{\text{real move}} + \underbrace{\ln\!\left(\frac{F^{new}_{t-1}}{F^{old}_{t-1}}\right)}_{\text{calendar spread}}",
        read="With roll masking on, returns on flagged switch days are treated as missing in correlations and as 'no signal' when they are used as a lagged predictor.",
        caution="Roll days are estimated from exchange expiry rules, not from contract-level data, so a flag can be a day off. Compare results with masking on and off; conclusions that flip are not trustworthy.",
    ),
    "nonsync": dict(
        title="Non-synchronous closing times", group="Data",
        plain="Commodity futures settle in the early afternoon (about 1:30-2:30 pm New York time) while stocks close at 4:00 pm. A sector's close therefore contains up to two and a half more hours of news than the commodity's settlement price on the same date.",
        read="This timing gap can create a fake 'sector leads commodity by one day' pattern, and it makes 'commodity leads sector' harder to find. A commodity-leads result at lag 1 therefore survives a bias that works against it.",
    ),
    # ---------------- method 1 ----------------
    "ccf": dict(
        title="Cross-correlation function", group="Method 1: cross-correlation",
        plain="Line the commodity's returns up against the sector's returns, slide one series forward or backward by k periods, and measure the correlation at each shift.",
        formula=r"\rho(k) = \mathrm{corr}\!\left(r^{com}_{t-k},\; r^{sec}_{t}\right)",
        read="Positive lag k: the commodity's move k periods ago compared with the sector's move today (commodity leads). Lag 0: same day. Negative lag: the sector moved first.",
        caution="Checking many lags and picking the tallest bar inflates the chance of a lucky hit; the 'best lag' p-value here is multiplied by the number of lags examined (Bonferroni).",
    ),
    "corr0": dict(
        title="Same-period correlation", group="Method 1: cross-correlation",
        plain="How closely the two move together within the same day (or week, or month). It ranges from -1 to +1.",
        formula=r"\rho(0) = \frac{\mathrm{cov}(r^{com}_t, r^{sec}_t)}{\sigma_{com}\,\sigma_{sec}}",
        read="{value} means the two share about {r2pct} of their variation in the same period. This measures co-movement, not prediction: nothing here can be traded on in advance.",
    ),
    "ccf_lead": dict(
        title="Strongest lead correlation", group="Method 1: cross-correlation",
        plain="Among the lags where the commodity moves first, the one with the largest correlation.",
        read="The largest lead correlation is {value} at lag {lag}: the commodity's move {lag} period(s) earlier explains about {r2pct} of the sector's move. Adjusted p-value {p}.",
        caution="Lead correlations in liquid markets are tiny. A correlation of 0.03 on 6,000 days can be statistically real and still far too small to trade after costs.",
    ),
    "band": dict(
        title="95% significance band", group="Method 1: cross-correlation",
        plain="If the two series were unrelated, about 95% of sample correlations would fall inside this band purely by chance.",
        formula=r"\pm \frac{1.96}{\sqrt{n}}",
        read="Bars that poke outside the band are unlikely to be pure chance one at a time; with many lags on the chart, expect about 1 in 20 to cross it by luck alone.",
    ),
    # ---------------- method 2 ----------------
    "granger": dict(
        title="Granger causality test", group="Method 2: Granger causality",
        plain="Asks one question: once you already know the sector's own recent returns (and yesterday's market, dollar, VIX and interest-rate moves), does knowing the commodity's recent returns improve the prediction of the sector's next return?",
        formula=r"r^{sec}_t = a + \sum_{i=1}^{p} \phi_i\, r^{sec}_{t-i} + \sum_{i=1}^{p} \beta_i\, r^{com}_{t-i} + \gamma' z_{t-1} + \varepsilon_t,\qquad H_0:\ \beta_1=\dots=\beta_p=0",
        read="p-value {p}: if the commodity truly added nothing, a result at least this strong would show up about {pct} of the time. Below 0.05 is the conventional line for 'adds predictive information'.",
        caution="'Granger causality' means predictive ordering, not cause and effect. A third factor that hits the commodity first and the sector later produces the same result.",
    ),
    "granger_robust": dict(
        title="Robust (Newey-West) Granger test", group="Method 2: Granger causality",
        plain="The same test, recomputed so that it stays valid when volatility comes in clusters, as it does in daily market data. The classical F-test assumes constant volatility and overstates significance when that fails.",
        formula=r"W = \hat\beta'\,\big[\widehat{V}_{HAC}(\hat\beta)\big]^{-1}\hat\beta \;\sim\; \chi^2_p",
        read="Robust p-value {p}. This is the version used for the pair scan and the shortlist.",
    ),
    "bic": dict(
        title="Lag selection by BIC", group="Method 2: Granger causality",
        plain="The Bayesian information criterion picks how many past periods to include by trading off fit against complexity. The lag length with the lowest BIC wins.",
        formula=r"\mathrm{BIC}(p) = n\,\ln\!\left(\frac{SSR_p}{n}\right) + k_p \ln n",
        read="BIC chose {lag} lag(s). A short choice means extra lags did not improve the fit enough to justify themselves.",
    ),
    "reverse": dict(
        title="Reverse direction test", group="Method 2: Granger causality",
        plain="The same Granger test run backwards: does the sector's past help predict the commodity?",
        read="Reverse p-value {p}. If both directions are significant the two markets feed back on each other; if only the reverse is significant, the stock market is the one moving first (often an artefact of the later equity close).",
    ),
    # ---------------- method 3 ----------------
    "lagreg": dict(
        title="Lagged (distributed-lag) regression", group="Method 3: lagged regression",
        plain="Estimates how much of a commodity move shows up in the sector's return 1, 2, ... K periods later, one coefficient per lag, holding the sector's own previous return and the lagged controls fixed.",
        formula=r"r^{sec}_t = a + \sum_{k=1}^{K} b_k\, r^{com}_{t-k} + c\, r^{sec}_{t-1} + \gamma' z_{t-1} + \varepsilon_t",
        read="Each bar is one b_k. A coefficient of 0.02 at lag 1 means a 1% commodity rise is followed, on average, by a 0.02% sector move the next period.",
    ),
    "sum_beta": dict(
        title="Total lagged effect (sum of lag coefficients)", group="Method 3: lagged regression",
        plain="Adds the lag coefficients to give the total delayed response of the sector to a commodity move.",
        formula=r"\textstyle\sum_{k=1}^{K} \hat b_k",
        read="{value}: a 1% commodity move is followed by a total sector move of about {pct_effect} over the next {lags} period(s). Sign tells direction: negative means the sector tends to fall after the commodity rises.",
    ),
    "joint_p": dict(
        title="Joint significance of the commodity lags", group="Method 3: lagged regression",
        plain="Tests all the lag coefficients at once, so one lucky lag out of several does not count as a finding.",
        read="p-value {p}: the chance of lag coefficients this large if the commodity truly had no delayed effect.",
    ),
    "r2": dict(
        title="R-squared and incremental R-squared", group="Method 3: lagged regression",
        plain="R-squared is the share of the sector's return variation the model explains. Incremental R-squared is the extra share explained by adding the commodity lags to the control model.",
        formula=r"R^2 = 1 - \frac{SSR}{SST},\qquad \Delta R^2 = R^2_{full} - R^2_{control}",
        read="Incremental R-squared {value}. For daily returns, values around 0.1%-0.5% are typical even for genuine predictors; anything above 1% deserves suspicion.",
    ),
    "hac": dict(
        title="Newey-West (HAC) standard errors", group="Method 3: lagged regression",
        plain="Standard errors that remain valid when the size of the errors changes over time (volatility clustering) and when errors are correlated from one day to the next.",
        formula=r"\widehat V = (X'X)^{-1}\Big[\hat\Gamma_0 + \sum_{l=1}^{L} \big(1-\tfrac{l}{L+1}\big)(\hat\Gamma_l + \hat\Gamma_l')\Big](X'X)^{-1},\quad L = \lfloor 4 (n/100)^{2/9} \rfloor",
        read="All t-statistics and p-values in the regressions use these errors.",
    ),
    "oos_r2": dict(
        title="Out-of-sample R-squared", group="Method 3: lagged regression",
        plain="A forecast test that cannot peek at the future: the model is re-estimated using only past data, forecasts the next block, and its errors are compared with a benchmark's. Positive means the commodity lags reduced forecast error.",
        formula=r"R^2_{OOS} = 1 - \frac{\sum_t (r_t - \hat r^{full}_t)^2}{\sum_t (r_t - \hat r^{bench}_t)^2}",
        read="{value} against the control model (same model without the commodity). Positive: adding the commodity helped real forecasts. Negative: it only looked useful in hindsight.",
        caution="This is the baseline (control) forecast for the later econometric model. It ignores trading costs.",
    ),
    "clark_west": dict(
        title="Clark-West test", group="Method 3: lagged regression",
        plain="A significance test for whether the larger forecasting model truly beats the smaller one out of sample, adjusting for the extra noise that comes from estimating more coefficients.",
        formula=r"f_t = (r_t-\hat r^{c}_t)^2 - \big[(r_t-\hat r^{f}_t)^2 - (\hat r^{c}_t-\hat r^{f}_t)^2\big],\quad H_0: E[f_t]\le 0",
        read="p-value {p}. Below 0.05 means the forecast improvement is unlikely to be luck.",
    ),
    "hit_rate": dict(
        title="Directional hit rate", group="Method 3: lagged regression",
        plain="How often the out-of-sample forecast got the direction (up or down) right.",
        read="{value} with the commodity versus {control} without it. 50% is a coin flip; sector ETFs rise on slightly more than half of days, so a little above 50% is not skill by itself.",
    ),
    # ---------------- method 4 ----------------
    "rolling": dict(
        title="Rolling correlation", group="Method 4: rolling correlation",
        plain="The correlation recomputed inside a moving window (for example the latest 252 trading days), so you can watch a relationship strengthen, fade or flip sign.",
        formula=r"\rho_t(k) = \mathrm{corr}\big(r^{com}_{s-k},\, r^{sec}_{s}\big)\ \text{for}\ s \in (t-W,\ t]",
        read="A line that stays on one side of zero means a stable relationship. A line that wanders across zero means the full-sample average hides periods where the relationship was absent or reversed.",
        caution="Neighbouring points share almost all of their data, so smooth swings are partly built in by the method.",
    ),
    "stability": dict(
        title="Sign stability", group="Stability",
        plain="The share of rolling windows in which the total lagged effect has the same sign as it does over the whole sample.",
        read="{value} of windows agree with the full-sample sign. About 50% is what pure noise gives; the shortlist requires at least 60%.",
    ),
    "sig_share": dict(
        title="Share of windows individually significant", group="Stability",
        plain="How many rolling windows show a significant lagged effect on their own.",
        read="{value}. With no real relationship about 5% of windows cross the 0.05 line by chance.",
    ),
    "regime": dict(
        title="Market regimes", group="Stability",
        plain="The sample is split by market conditions known the day before (calm or stressed, recession or expansion, commodity trending up or down, and so on) and the lagged relationship is re-estimated inside each group.",
        read="If the total lagged effect differs across regimes and the difference test has a small p-value, the relationship is conditional: it works in some market conditions and not others.",
    ),
    # ---------------- inference ----------------
    "pvalue": dict(
        title="p-value", group="Inference",
        plain="The probability of seeing a result at least this strong if there were truly nothing going on. Small means 'hard to explain by chance'.",
        read="It is not the probability that the finding is true, and it says nothing about how large or useful the effect is.",
    ),
    "fdr": dict(
        title="False discovery rate (Benjamini-Hochberg q-value)", group="Inference",
        plain="When you test 110 pairs, about 5 will pass a 0.05 test by luck alone. The q-value adjusts each p-value for the number of tests so that, among the pairs you call discoveries, the expected share of false ones stays under the chosen level.",
        formula=r"q_{(i)} = \min_{j\ge i}\ \frac{m\, p_{(j)}}{j}",
        read="q = {value}. Pairs with q below 0.10 are kept: at most about 10% of them should be false alarms.",
    ),
    "bonferroni": dict(
        title="Bonferroni correction", group="Inference",
        plain="The strictest multiple-testing fix: multiply each p-value by the number of tests.",
        formula=r"p^{adj} = \min(1,\ m\,p)",
        read="Survivors are very unlikely to be flukes, at the cost of missing weaker real effects.",
    ),
    "verdict": dict(
        title="Shortlist verdict", group="Inference",
        plain="Three independent checks for 'commodity leads sector'. A: significant after false-discovery control (q < 0.10). B: the effect keeps its sign in at least 60% of rolling windows. C: adding the commodity lowers out-of-sample forecast error.",
        read="Strong = all three. Moderate = A plus one more. Fragile = A only (significant in hindsight but unstable and not useful for forecasting). No evidence = fails A.",
    ),
    # ---------------- validation / events ----------------
    "synthetic": dict(
        title="Synthetic validation", group="Validation",
        plain="A test with a known answer. Real commodity and sector returns are used, but the sector series is rotated in time by several years so any true link is destroyed. A relationship with a chosen lag and strength is then planted, and each method is asked to find it.",
        formula=r"\tilde r^{sec}_t = r^{sec}_{t+\text{offset}} + s\,\frac{\sigma_{sec}}{\sigma_{com}}\, r^{com}_{t-L}",
        read="Detection rate at strength 0 is the false-alarm rate and should sit near 5%. Detection rate at positive strength is the method's power. Lag accuracy is how often the method names the planted lag.",
    ),
    "power": dict(
        title="Power and false-positive rate", group="Validation",
        plain="Power is the chance a method finds a relationship that really exists. The false-positive rate is the chance it 'finds' one that does not.",
        read="A good method has a false-positive rate near its stated 5% and power that climbs quickly as the planted effect grows.",
    ),
    "local_projection": dict(
        title="Event response (local projection)", group="Events",
        plain="Measures the sector's reaction 0, 1, 2 ... days after a commodity move, separately for commodity moves that happen on scheduled-report days and on ordinary days.",
        formula=r"r^{sec}_{t+h} = a_h + d_h E_t + b_h\, r^{com}_t + c_h\,(r^{com}_t \times E_t) + \varepsilon_{t+h}",
        read="At day 0 the bar is the same-day reaction. Bars at days 1 and later show what the sector did afterwards. If the later bars are near zero, the sector absorbed the news within the day; if they are not, the reaction was delayed.",
    ),
    "driesprong": dict(
        title="Driesprong, Jacobsen and Maat (2008)", group="Literature",
        plain="'Striking oil: Another puzzle?', Journal of Financial Economics 89(2), 307-327. The authors regress each month's stock-market return on the previous month's oil-price change and report that oil-price rises tend to be followed by lower stock returns, which they interpret as investors under-reacting to oil news.",
        formula=r"r^{stock}_t = \mu + \alpha\, r^{oil}_{t-1} + \varepsilon_t",
        read="A negative, significant alpha in the replication table agrees with the published direction. The original sample ended in the early 2000s, so a weaker or absent effect in later data is itself a finding.",
    ),
    # ---------------- the lead-lag model ----------------
    "model_var": dict(
        title="The lead-lag model (VARX)", group="The lead-lag model",
        plain="Two equations estimated together. One predicts today's sector return, the other today's commodity return, each from the recent past of BOTH series plus yesterday's market controls. 'The commodity leads' means the commodity's past helps in the sector's equation; 'the sector leads' means the reverse. Everything else the model reports is calculated from these two equations.",
        formula=r"\begin{aligned} x_t &= c_x + \sum_{i=1}^{p} a_i x_{t-i} + \sum_{i=1}^{p} b_i y_{t-i} + g_x' w_{t-1} + u_{x,t} \\ y_t &= c_y + \sum_{i=1}^{p} d_i x_{t-i} + \sum_{i=1}^{p} f_i y_{t-i} + g_y' w_{t-1} + u_{y,t} \end{aligned}",
        read="x is the commodity and y the sector. The d coefficients carry 'commodity leads sector'; the b coefficients carry 'sector leads commodity'; the correlation between the two errors u carries the same-period link.",
        caution="The model is linear. A lead that only appears after very large moves, or only in volatility, will not show up in d; the volatility block and the model-free cross-checks cover those cases.",
    ),
    "model_order": dict(
        title="Lag order selection (AIC, BIC, HQ)", group="The lead-lag model",
        plain="How many periods of history each equation uses. Each criterion rewards fit and charges a price per extra coefficient; BIC charges the most and picks the shortest model, AIC the least.",
        formula=r"\mathrm{AIC}(p) = \ln|\hat\Sigma_p| + \frac{2K}{n},\qquad \mathrm{BIC}(p) = \ln|\hat\Sigma_p| + \frac{K\ln n}{n},\qquad \mathrm{HQ}(p) = \ln|\hat\Sigma_p| + \frac{2K\ln\ln n}{n}",
        read="The model uses the AIC choice by default: a model that is too short can miss a lead sitting at a longer lag, while a few unnecessary lags cost little with thousands of observations.",
    ),
    "geweke": dict(
        title="Geweke decomposition of linear dependence", group="The lead-lag model",
        plain="Splits everything that links the two series into three parts that add up exactly: the commodity leading the sector, the sector leading the commodity, and the two moving in the same period.",
        formula=r"F_{x\to y} = \ln\frac{\sigma^2(y \mid \text{own past})}{\sigma^2(y \mid \text{own past},\, x\ \text{past})},\qquad F_{x\cdot y} = -\ln(1-\rho_u^2),\qquad F_{x,y} = F_{x\to y} + F_{y\to x} + F_{x\cdot y}",
        read="A share of {value} for 'commodity leads' means that fraction of the total link between the two is delayed in that direction. For daily returns the same-period share is usually above 90%.",
        caution="The same-period share cannot say who caused whom within the day; see non-synchronous closing times.",
    ),
    "irf": dict(
        title="Impulse response function", group="The lead-lag model",
        plain="The path the sector is expected to follow over the next days after a 1-unit surprise in the commodity, according to the fitted model. It converts the regression coefficients into the answer to 'what happens next, and for how long?'",
        formula=r"y_{t+h} - E_{t-1}[y_{t+h}] = \Psi_h\, u_t,\qquad \Psi_0 = I,\quad \Psi_h = \sum_{i=1}^{\min(h,p)} \Psi_{h-i} A_i",
        read="Horizon 0 is the same-period move. Bars at horizons 1 and later are the delayed response. A band that excludes zero means that response is statistically distinguishable from nothing.",
    ),
    "pure_lead": dict(
        title="Pure lead response", group="The lead-lag model",
        plain="The response of the sector to the part of a commodity move that the sector did NOT share on the day it happened. The sector starts at zero, so anything that follows is information it had not yet priced. This is the strict definition of a lead.",
        formula=r"\text{pure}_h = [\Psi_h]_{yx},\qquad \text{total}_h = \frac{[\Psi_h \Sigma]_{yx}}{\Sigma_{xx}}",
        read="The 'total' response lets the sector move with the commodity on day 0 and then also follow its own momentum; the 'pure lead' response removes both. Delayed pure response {value} means a 1% commodity-specific surprise is followed by that many percent in the sector over the following periods.",
    ),
    "wild_bootstrap": dict(
        title="Wild bootstrap confidence bands", group="The lead-lag model",
        plain="To see how much an estimate could move by chance, the model's own errors are re-used with random signs to create hundreds of alternative histories, and the model is re-estimated on each. The spread of the results is the band.",
        formula=r"u^*_t = \eta_t\, \hat u_t,\quad \eta_t = \pm 1 \text{ with equal probability},\qquad z^*_t = \hat B' X_t + u^*_t",
        read="Both equations' errors on a given date get the same sign, so the same-period correlation and the bursts of volatility in the real data are kept. That makes the bands honest for fat-tailed, volatility-clustered returns.",
    ),
    "lag_posterior": dict(
        title="Posterior probability of a lead, and of each lag", group="The lead-lag model",
        plain="A direct answer to two questions: how likely is it that a lead exists at all, and if it does, at which lag? The model 'no lead' competes against 'a lead at exactly lag 1', 'exactly lag 2', and so on, starting from even odds.",
        formula=r"P(M_k \mid \text{data}) \propto P(M_k)\, \exp\!\left(-\tfrac12 \mathrm{BIC}_k\right),\qquad P(M_0) = \tfrac12,\quad P(M_k) = \tfrac{1}{2L}",
        read="P(lead) = {value}. Values near 1 mean the data strongly favour a lead; values near 0 mean they favour none; values around 0.5 mean the data cannot tell. This rule is deliberately hard to convince: with thousands of observations it needs a t-statistic of roughly 3.5 or more.",
        caution="It considers one lag at a time. A lead spread thinly over several lags can be real (the Granger test will see it) and still score low here.",
    ),
    "garch": dict(
        title="GARCH(1,1) volatility", group="The lead-lag model",
        plain="Market volatility comes in bursts: calm stretches and turbulent stretches. GARCH describes today's variance as a mix of a long-run level, yesterday's squared surprise, and yesterday's variance.",
        formula=r"h_t = \omega + \alpha\, u_{t-1}^2 + \beta\, h_{t-1}",
        read="alpha is the reaction to news, beta the memory. alpha + beta (persistence) near 1 means turbulence fades slowly; the half-life is how many periods it takes for a volatility shock to halve. The model uses h to down-weight turbulent days (the 'volatility-weighted' test).",
    ),
    "vol_lead": dict(
        title="Volatility lead (GARCH-X)", group="The lead-lag model",
        plain="Asks a different question from the return lead: does turbulence in one market spill into the other the next period, even if the direction of the move is not predictable?",
        formula=r"h^{y}_t = \omega + \alpha\, u_{y,t-1}^2 + \beta\, h^{y}_{t-1} + \gamma\, u_{x,t-1}^2,\qquad H_0: \gamma = 0",
        read="A small p-value means a large commodity surprise yesterday (up or down) raises the sector's risk today beyond what the sector's own history implies.",
        caution="This predicts the size of moves, not their direction.",
    ),
    "tvp": dict(
        title="Time-varying lead (Kalman filter)", group="The lead-lag model",
        plain="Lets the strength of the lead drift over time instead of assuming one value for the whole sample. The line shows the best estimate of the lead's strength at each date, using all the data.",
        formula=r"\tilde y_t = \beta_t\, s_t + e_t,\qquad \beta_t = \beta_{t-1} + \eta_t,\qquad s_t = \sum_{k=1}^{p} \hat d_k x_{t-k}",
        read="The value is a multiplier of the full-sample lead pattern: 1 means the lead is at its average strength, 0 means it is switched off, a negative value means it has reversed. Where the band excludes zero the lead was credibly present at that time.",
        caution="With volatility weighting, the constant-lead value can differ from 1: it then says how strong the lead is on ordinary days rather than on average.",
    ),
    "fluctuation": dict(
        title="Fluctuation test for a break in the lead", group="The lead-lag model",
        plain="Tracks whether the lead relationship fits equally well in every part of the sample. If the lead changed at some point, the running total of 'signal times error' drifts away from zero and comes back, and the test measures the largest drift.",
        formula=r"W_n(r) = \frac{1}{\hat\sigma\sqrt{n}} \sum_{t \le rn} s_t\, \hat u_t,\qquad \sup_r |W_n(r)| \Rightarrow \sup_r |B^0(r)|",
        read="A p-value under 0.05 means the lead was not constant; the reported date is where the change most likely happened.",
    ),
    "model_verdict": dict(
        title="Model verdict", group="The lead-lag model",
        plain="Five checks. (1) Granger test: the commodity's past enters the sector's equation. (2) Impulse response: the delayed pure-lead response differs from zero in the bootstrap. (3) Lag posterior: the data favour a lead over no lead. (4) Out of sample: adding the commodity lowered the forecast error on data the model had not seen. (5) Stability: no break in the lead.",
        read="Strong: check 1 plus at least three of the others. Moderate: check 1 plus two. Tentative: check 1 with less support, or checks 2 and 3 without 1. In the all-pairs scan, check 1 uses false-discovery-adjusted q-values (below 0.10) because hundreds of pairs are tested.",
        caution="The direction label uses the Granger tests in both directions; 'Feedback' means each series helps predict the other.",
    ),
    "surrogate": dict(
        title="Surrogate cross-correlation test", group="The lead-lag model",
        plain="A check that does not rely on the model. The commodity's returns are given random signs many times over; this keeps how big each day's move was but destroys any real link to the sector. If the real data's strongest lagged correlation beats nearly all of the scrambled versions, it is unlikely to be luck.",
        formula=r"p = \frac{1 + \#\{b : \max_{k} |\rho^{*}_b(k)| \ge \max_{k} |\hat\rho(k)|\}}{1 + B}",
        read="The maximum over lags is taken inside every scrambled version, so the p-value already accounts for having searched many lags.",
    ),
    "coherence": dict(
        title="Coherence and phase", group="The lead-lag model",
        plain="Separates slow swings from fast wiggles. Coherence (0 to 1) says how tightly the two series are linked at each speed; the phase says which one is ahead at that speed.",
        formula=r"C^2_{xy}(f) = \frac{|S_{xy}(f)|^2}{S_{xx}(f)\,S_{yy}(f)},\qquad \text{lead}(f) = -\frac{\arg S_{xy}(f)}{2\pi f}",
        read="A positive lead means the commodity is ahead at that cycle length. A lead close to zero with high coherence means they move together.",
        caution="A lead longer than half the cycle length cannot be told apart from a lag; trust the phase only for cycles much longer than the lead.",
    ),
    "map_strength": dict(
        title="Link strength on the relationship map", group="The lead-lag model",
        plain="Every link on the map is measured on one scale: how much of one market's movement is explained by the other. For same-period co-movement it comes from the correlation; for a lead it is how much the leader's past improves the forecast of the follower.",
        formula=r"F_{same} = -\ln(1-\rho^2),\qquad F_{x\to y} = \ln\frac{SSR_{\text{without }x}}{SSR_{\text{with }x}} - \frac{q}{n}",
        read="1 - exp(-F) is the share of variation explained, so F = 0.01 is about 1%. Lead strengths subtract q/n, the value an unrelated pair would reach by chance with q lags and n observations, so an unrelated pair scores zero.",
        caution="Through-time frames are re-estimated on a few years each, without controls, so they are noisier than the whole-sample numbers.",
    ),
    "shock_lab": dict(
        title="Shock lab: scaled impulse responses", group="The lead-lag model",
        plain="For the chosen commodity, the lead-lag model is fitted to it and each of the 11 sector ETFs, with the sector's own lags and yesterday's market, dollar, VIX and rate moves as controls. Each fit gives the sector's response, period by period, to a surprise move in the commodity. Responses are proportional to the size of the move, so the lab scales them to the shock you choose. 'With same-day move' lets the sector make its usual same-period move alongside the commodity; 'Delayed only' keeps just the part of the commodity's move that the sector had not shared on the day, so the sector starts at zero and anything after that is a genuine delay.",
        formula=r"\Delta y_{t+h} = \ln(1+s)\,\psi_h,\qquad \text{shown as } 100\,(e^{\Delta y}-1)\%,\qquad \psi_h = \frac{(\Psi_h\Sigma)_{y,x}}{\sigma_{xx}}",
        read="The bands are 95% wild-bootstrap intervals (400 replications), for each period and for the running total. A delayed response is believable only if its band excludes zero.",
        caution="A response is the model's average reaction over the whole sample. It is not a forecast for any particular day, and real moves of the size chosen often happened in unusual markets.",
    ),
    "robustness": dict(
        title="Robustness checks", group="Validation",
        plain="A result is only worth trusting if it does not depend on one arbitrary choice. Every pair is re-tested with futures roll days left in, without the lagged control variables, with a fixed lag length instead of one chosen by BIC, with extreme days clipped, without 2020, and in three separate periods (1998-2007, 2008-2019, 2020 onward). False-discovery control is applied again inside each setting.",
        read="A pair that survives in most settings is a candidate for modelling. A pair that appears in only one setting is most likely luck or an artefact of that setting.",
        caution="Sub-periods are shorter, so each test has less power; a pair can disappear there because the sample is small, not because the effect is gone.",
    ),
    "placebo": dict(
        title="Placebo (random-date) test", group="Validation",
        plain="To check whether an event result could be luck, the same calculation is repeated thousands of times on randomly chosen trading days instead of the real event days. The share of random draws that look at least as impressive as the real events is the placebo p-value.",
        formula=r"p_{placebo} = \frac{1}{B}\sum_{b=1}^{B} \mathbf{1}\{\hat d_b \ge \hat d_{events}\}",
        read="A small placebo p-value (say under 0.05) means random days rarely produce a result this strong. A larger one means the event days are not special.",
        caution="It does not fix a biased choice of event dates; it only measures how unusual the result is relative to random days.",
    ),
    "network": dict(
        title="Lead-lag network and net-lead score", group="The lead-lag model",
        plain="Every series is tested against every other in both directions. A series' net-lead score is the predictive strength it sends to others minus what it receives.",
        formula=r"\text{net lead}_i = \sum_{j \ne i} F_{i\to j} - \sum_{j \ne i} F_{j\to i}",
        read="Series at the top tend to move first; series at the bottom tend to follow. 'Market-adjusted' removes what yesterday's S&P 500, dollar, VIX and yields already explain.",
        caution="Markets that close later in the day mechanically look like leaders of markets that close earlier.",
    ),
}


def explain(key: str, **ctx) -> dict:
    """Entry with the 'read' text filled in from the numbers on screen."""
    e = dict(G[key])

    class _Safe(dict):
        def __missing__(self, k):
            return "{" + k + "}"

    e["read"] = e.get("read", "").format_map(_Safe(ctx))
    return e
