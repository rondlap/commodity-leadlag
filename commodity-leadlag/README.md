# Commodity Lead-Lag Diagnostic Platform

An interactive research tool that tests which commodity price movements lead the returns of U.S. sector ETFs, how long the lags are, and whether the relationships hold up over time and across market conditions.

## Run it

**Mac:** double-click `Start Platform.command`. The first run creates a private Python environment, installs the packages, downloads the data, runs the full scan and the self-test, then opens the app at http://localhost:8501. Later runs check for newer data, then open the app.

**Any system:**

```
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt   # Windows: .venv\Scripts\python
.venv/bin/python -m leadlag.build                     # download data + run the scan
.venv/bin/python -m leadlag.selftest                  # optional checks
.venv/bin/python -m streamlit run app.py
```

Always call tools as `.venv/bin/python -m ...`. The environment's own launcher scripts (`.venv/bin/pip`, `.venv/bin/streamlit`)
record the folder they were created in and stop working if the project folder is moved; `python -m` keeps working.

If FRED blocks automated downloads, save each FRED series as a CSV in `data/manual/<SERIES_ID>.csv` (set the start date to
1998-01-01 before downloading; FRED's default is the last five years). The build uses those files instead of the network.

`python -m leadlag.build --demo` builds a simulated database for offline use. `--scan` re-runs the analysis on the existing data.

## The lead-lag model

The platform's four diagnostic methods are joined by one fully specified statistical model of who moves first
(`leadlag/model.py`; full specification in [docs/MODEL.md](docs/MODEL.md)). For a candidate leader x and follower y it estimates a
two-equation VARX system with GARCH(1,1) volatility, and reports:

- lag order selection (AIC, BIC, HQ) and both equations with robust standard errors
- Granger tests in both directions (classical, Newey-West robust, and volatility-weighted)
- the Geweke split of the total link into x-leads, y-leads and same-period shares
- impulse responses (total and "pure lead") with wild-bootstrap confidence bands
- a posterior probability that a lead exists, and a posterior distribution over the lag
- a volatility-lead test (GARCH-X), a Kalman-filtered time-varying lead, and a break test
- an out-of-sample forecast test, residual diagnostics, a next-period forecast, and a five-check verdict

```
.venv/bin/python -m leadlag.detector pair WTI XLE                       # full report for one pair
.venv/bin/python -m leadlag.detector pair COPPER XLB --freq W --target excess --out reports
.venv/bin/python -m leadlag.detector csv my_prices.csv --x A --y B      # your own data
.venv/bin/python -m leadlag.detector network                            # who leads whom, all series
.venv/bin/python -m leadlag.build --model                               # refit the model to every pair
```

From Python:

```python
from leadlag import model as M
res = M.fit(x_returns, y_returns, controls, M.ModelSpec(max_lag=10, n_boot=500))
print(res.summary())      # the full report
res.row()                 # one flat record
res.irf["xy"]["pure"]     # impulse response of y to x-specific news
```

In the app, the **Overview** is a scroll-driven story of the main findings (every number computed live from the database), the **Shock lab** lets you move a commodity by a chosen percentage and watch all 11 sectors respond day by day with 95% bands, and the **Relationship map** section draws all commodities and sectors as an animated network (floating map, flow diagram, bubble grid) with size showing strength, and the **Lead-lag model** section shows the same model for one pair, all pairs, the network, or an uploaded CSV.

## Keeping the data current

The data updates itself; nothing needs to be run by hand.

1. **Every U.S. trading day** a scheduled GitHub job (`.github/workflows/refresh-data.yml` at the repository root) runs
   `python -m leadlag.refresh`. That downloads every series again, re-runs the pair scan, the model scan and the
   robustness checks, and checks the result. It runs at 22:41 UTC, after the New York close, and tries again at 04:23 UTC.
2. **It publishes only a database that passes every check:** all commodities, sector ETFs and the S&P 500 downloaded;
   the data is not older and has no fewer trading days than the published copy; the WTI-XLE correlation is in a sensible
   range; every results table is present; the self-test passes. If anything fails, nothing is published and the
   previous database stays live. The good database goes to the `data-latest` release of the repository.
3. **The app downloads it** in the background every few hours (`leadlag/updater.py`), checks it again, and only then swaps
   it in as `data/live/leadlag.db`. The Mac launcher does the same check before it opens the app. If there is no network,
   the app keeps using the last good copy.
4. **The research snapshot never changes.** `data/snapshot_2026-11-25.db` is the data behind the numbers in the written
   report. Use the Dataset switch in the sidebar to change between Latest and Snapshot.

To run the update straight away: on GitHub open **Actions**, then **Refresh data**, then **Run workflow**. A run takes
about 20 minutes. If a run fails, GitHub emails the repository owner, and the Actions page shows which check failed.
**Rebuild here** at the bottom of Data and cleaning rebuilds on your own computer, with the same checks.

## What is inside

| Path | Purpose |
|---|---|
| `app.py` | The Streamlit application (ten sections) |
| `leadlag/config.py` | The research universe: tickers, hypotheses, settings |
| `leadlag/data.py` | Download, cleaning, trading-calendar alignment, roll flags, SQLite storage |
| `leadlag/stats.py` | Cross-correlation, Granger causality, lagged regression, rolling correlation, walk-forward forecast, multiple-testing corrections, stationarity |
| `leadlag/regimes.py` | Market-regime definitions and regime comparison |
| `leadlag/events.py` | Scheduled-report calendars and event-response estimates |
| `leadlag/synthetic.py` | Planted-lag validation of the four methods |
| `leadlag/pipeline.py` | Runs everything on every pair and grades the results |
| `leadlag/model.py` | The lead-lag model: VARX estimation, Granger and Geweke measures, impulse responses, lag posterior, verdict, report |
| `leadlag/garch.py` | GARCH(1,1) and GARCH-X by quasi-maximum likelihood (volatility block, volatility-lead test) |
| `leadlag/kalman.py` | State-space model of a time-varying lead (Kalman filter and smoother) |
| `leadlag/robust.py` | Model-free cross-checks: surrogate cross-correlation test, coherence and phase |
| `leadlag/robustness.py` | Robustness checks across nine settings and the OPEC placebo test |
| `leadlag/network.py` | Lead-lag network and net-lead ranking across all series |
| `leadlag/detector.py` | Command line and helpers: one pair, your own CSV, full scan, network |
| `leadlag/model_page.py` | The app's Lead-lag model section |
| `leadlag/map_page.py`, `leadlag/mapdata.py` | The Relationship map section and its link strengths |
| `leadlag/story.py` | The Overview: the scroll-driven story of the findings |
| `leadlag/shock_lab.py` | The Shock lab: scaled impulse responses of every sector to a commodity move |
| `leadlag/panels.py`, `leadlag/viz.py` | Interactive panels (lag scrubber, heatmap lens) and their shared base |
| `leadlag/ui.py` | The visual identity: colours, fonts, chart template, page headers |
| `static/fonts/` | JetBrains Mono and Space Grotesk fonts (SIL Open Font License), served by Streamlit's static folder |
| `leadlag/glossary.py` | Formula library and plain-English explanations |
| `leadlag/selftest.py` | Checks the statistics against statsmodels and known answers |
| `events/*.csv` | Editable lists of WASDE and OPEC dates |
| `leadlag/refresh.py`, `leadlag/updater.py` | Daily rebuild with checks; safe download and swap of the latest database |
| `data/leadlag.db` | The research database that ships with the code |
| `data/snapshot_2026-11-25.db` | Frozen copy: the data behind the written report |
| `data/live/` | The automatically downloaded latest database (not in git) |

## Data

- 10 commodities: continuous front-month futures from Yahoo Finance (WTI, Brent, natural gas, gasoline, copper, gold, silver, corn, wheat, soybeans).
- 11 Select Sector SPDR ETFs, dividend-adjusted.
- Controls: S&P 500, U.S. dollar index, VIX (Yahoo); 10-year and 2-year Treasury yields (FRED).
- Reference: WTI and Henry Hub spot prices and the NBER recession flag (FRED).

Requested start is January 1998. Sector ETFs begin in December 1998 (XLRE in 2015, XLC in 2018) and Yahoo's futures histories begin in 2000 (Brent in 2007), so most pairs have about 26 years of overlap.

## Method notes and limitations

- **Sign convention:** a positive lag means the commodity moved first.
- **Roll adjustment** uses exchange expiry rules to flag contract-switch days, because Yahoo does not publish contract-level history. Flags can be a day off. Metals are not flagged. Compare results with masking on and off.
- **Closing times differ:** futures settle 1.5 to 2.5 hours before the stock market closes. This works against finding "commodity leads" and can create a spurious "sector leads" result at lag 1.
- **Event calendars:** the two EIA calendars are rule-based approximations. `events/wasde_dates.csv` holds every WASDE release from 2000 to 2026 taken from USDA's ESMIS archive (WASDE was not published in October 2013, January 2019 and October 2025). `events/opec_meetings.csv` holds 45 OPEC / OPEC+ decisions (the original 34 landmark decisions plus every target-changing decision from 2025 onward and the UAE's exit), each checked against a press release or news report on 28 Dec 2026; the inclusion rule is in `events/README.md`.
- **Robustness:** `python -m leadlag.robustness` re-runs every pair test under nine settings (roll masking off, no controls, fixed lag, outliers clipped, 2020 removed, three sub-periods) and runs a 5,000-draw placebo test of the OPEC result. Results appear at the bottom of Scan and findings. The OPEC delayed drift (+0.54, z = 2.4 on all 45 days) disappears without 2020 (+0.05, z = 0.25), and random days produce a drift that large 4.4% of the time, so it is not treated as a finding.
- **Small samples:** monthly results rest on about 300 observations per pair, and 110 pairs are tested at once. The model flags any fit with fewer than 500 observations; treat monthly detections as candidates to re-test, not findings.
- **Multiple testing:** with 110 pairs per setting, about 5 pass a 5% test by luck. The shortlist uses Benjamini-Hochberg q-values, sign stability in rolling windows, and an out-of-sample forecast test.
- Statistical evidence of a lead is not evidence of a tradable strategy; no costs are modelled. Not investment advice.

## Hosting on Streamlit Community Cloud

1. Put this folder in a GitHub repository, including `data/leadlag.db` (Yahoo often blocks downloads from cloud servers, so ship the built database).
2. At share.streamlit.io choose the repository and `app.py` as the entry point.

## Reference

Driesprong, G., Jacobsen, B., and Maat, B. (2008). Striking oil: Another puzzle? *Journal of Financial Economics*, 89(2), 307-327.
