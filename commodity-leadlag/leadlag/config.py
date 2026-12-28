"""Universe definition: which series the platform downloads and how they are treated.

Everything the platform analyses is declared here, so changing the research
universe means editing this one file.
"""
import contextvars
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


class _ActiveDatabase(os.PathLike):
    """The database the current request reads. Behaves like a pathlib.Path, but which file it
    points to can be switched per session (latest data vs the frozen research snapshot)
    without changing any of the code that uses it."""

    def __init__(self, default):
        self._default = Path(default)
        self._var = contextvars.ContextVar("leadlag_db", default=None)

    def current(self) -> Path:
        return self._var.get() or self._default

    def use(self, path):
        self._var.set(Path(path) if path else None)

    def __fspath__(self):
        return str(self.current())

    def __str__(self):
        return str(self.current())

    def __repr__(self):
        return f"ActiveDatabase({self.current()})"

    def __truediv__(self, other):
        return self.current() / other

    def __getattr__(self, name):
        return getattr(self.current(), name)


BUNDLED_DB = DATA_DIR / "leadlag.db"                      # the copy that ships with the code
LIVE_DB = DATA_DIR / "live" / "leadlag.db"                # refreshed automatically (not in git)
SNAPSHOT_DB = DATA_DIR / "snapshot_2026-11-25.db"         # frozen: the numbers in the written report
SNAPSHOT_LABEL = "Research snapshot (data through 25 Nov 2026)"
DB_PATH = _ActiveDatabase(os.environ.get("LEADLAG_DB") or BUNDLED_DB)
# Where the daily refreshed database is published (GitHub release asset)
LATEST_DB_URL = os.environ.get(
    "LEADLAG_LATEST_URL", "https://github.com/rondlap/commodity-leadlag/releases/download/data-latest/leadlag.db")
EVENTS_DIR = ROOT / "events"
START = "1998-01-01"

# --- Commodities (Yahoo Finance continuous front-month futures) -------------
# roll: which expiry rule is used to flag the day the continuous series
#       switches contracts (see leadlag/data.py). None = not flagged.
COMMODITIES = {
    "WTI":      dict(name="WTI crude oil",  ticker="CL=F", group="Energy", roll="cl"),
    "BRENT":    dict(name="Brent crude oil", ticker="BZ=F", group="Energy", roll="month_end"),
    "NATGAS":   dict(name="Natural gas",    ticker="NG=F", group="Energy", roll="ng"),
    "GASOLINE": dict(name="RBOB gasoline",  ticker="RB=F", group="Energy", roll="month_end"),
    "COPPER":   dict(name="Copper",         ticker="HG=F", group="Metals", roll=None),
    "GOLD":     dict(name="Gold",           ticker="GC=F", group="Metals", roll=None),
    "SILVER":   dict(name="Silver",         ticker="SI=F", group="Metals", roll=None),
    "CORN":     dict(name="Corn",           ticker="ZC=F", group="Agriculture", roll="grain_cw"),
    "WHEAT":    dict(name="Wheat",          ticker="ZW=F", group="Agriculture", roll="grain_cw"),
    "SOYBEANS": dict(name="Soybeans",       ticker="ZS=F", group="Agriculture", roll="grain_s"),
}

# --- The 11 Select Sector SPDR ETFs (dividend-adjusted closes) --------------
SECTORS = {
    "XLE":  dict(name="Energy"),
    "XLB":  dict(name="Materials"),
    "XLI":  dict(name="Industrials"),
    "XLU":  dict(name="Utilities"),
    "XLF":  dict(name="Financials"),
    "XLK":  dict(name="Technology"),
    "XLV":  dict(name="Health Care"),
    "XLY":  dict(name="Consumer Discretionary"),
    "XLP":  dict(name="Consumer Staples"),
    "XLRE": dict(name="Real Estate"),
    "XLC":  dict(name="Communication Services"),
}

# --- Market-wide controls and reference series ------------------------------
# transform: "logret" = log return of a price/level, "diff" = first difference
CONTROLS = {
    "SPX":    dict(name="S&P 500 index",            source="yahoo", ticker="^GSPC",    transform="logret"),
    "DXY":    dict(name="U.S. dollar index",        source="yahoo", ticker="DX-Y.NYB", transform="logret"),
    "VIX":    dict(name="VIX volatility index",     source="yahoo", ticker="^VIX",     transform="diff", fred_fallback="VIXCLS"),
    "UST10Y": dict(name="10-year Treasury yield",   source="fred",  ticker="DGS10",    transform="diff", yahoo_fallback="^TNX"),
    "UST2Y":  dict(name="2-year Treasury yield",    source="fred",  ticker="DGS2",     transform="diff"),
}
REFERENCE = {
    "WTI_SPOT":    dict(name="WTI spot price (FRED)",       source="fred", ticker="DCOILWTICO", transform="logret"),
    "NATGAS_SPOT": dict(name="Henry Hub spot price (FRED)", source="fred", ticker="DHHNGSP",    transform="logret"),
    "USREC":       dict(name="NBER recession indicator",    source="fred", ticker="USREC",      transform="level"),
}
# Controls used (lagged one period) inside Granger tests and lagged regressions
REGRESSION_CONTROLS = ["SPX", "DXY", "VIX", "UST10Y"]

# --- Economic hypotheses: why each pair might be linked ---------------------
# kind: "direct"   = the commodity is the sector's main product or revenue driver
#       "indirect" = the commodity is an input cost, a demand signal or a macro barometer
HYPOTHESES = {
    ("WTI", "XLE"): ("direct", "Oil producers' revenue moves with the crude price; this is the benchmark pair."),
    ("WTI", "XLI"): ("indirect", "Fuel is a major cost for airlines, railroads and freight carriers held in XLI."),
    ("WTI", "XLY"): ("indirect", "Higher pump prices leave households less to spend on discretionary goods."),
    ("WTI", "XLB"): ("indirect", "Crude is the feedstock for petrochemicals and plastics producers."),
    ("WTI", "XLU"): ("indirect", "Energy prices feed into utility fuel costs and into inflation and rate expectations."),
    ("WTI", "XLF"): ("indirect", "Oil shocks change inflation and interest-rate expectations and energy-loan credit risk."),
    ("BRENT", "XLE"): ("direct", "Brent is the global crude benchmark that prices international production."),
    ("BRENT", "XLI"): ("indirect", "Global fuel costs for transport and heavy industry."),
    ("BRENT", "XLB"): ("indirect", "Feedstock costs for chemicals with global operations."),
    ("NATGAS", "XLU"): ("indirect", "Gas is the largest fuel for U.S. power generation, so it drives utility costs."),
    ("NATGAS", "XLB"): ("indirect", "Gas is the main feedstock for fertilizer and many chemicals."),
    ("NATGAS", "XLE"): ("direct", "Gas producers and pipelines earn revenue tied to the gas price."),
    ("NATGAS", "XLI"): ("indirect", "Industrial heat and power costs."),
    ("GASOLINE", "XLY"): ("indirect", "Gasoline is the most visible energy cost for consumers."),
    ("GASOLINE", "XLE"): ("direct", "Refiners' margins depend on gasoline relative to crude."),
    ("GASOLINE", "XLP"): ("indirect", "Fuel costs compete with staples in household budgets and raise distribution costs."),
    ("GASOLINE", "XLI"): ("indirect", "Fuel costs for transport companies."),
    ("COPPER", "XLB"): ("direct", "Copper miners such as Freeport-McMoRan are held in XLB."),
    ("COPPER", "XLI"): ("indirect", "Copper demand tracks construction and manufacturing activity (\"Dr. Copper\")."),
    ("COPPER", "XLK"): ("indirect", "Copper is a key input for electronics, data centers and electrification."),
    ("COPPER", "XLF"): ("indirect", "Copper is treated as a barometer of global growth, which drives credit demand."),
    ("GOLD", "XLB"): ("direct", "Gold miners such as Newmont are held in XLB."),
    ("GOLD", "XLF"): ("indirect", "Gold responds to real interest rates and financial stress, both central to banks."),
    ("GOLD", "XLU"): ("indirect", "Both are treated as defensive, rate-sensitive assets."),
    ("GOLD", "XLK"): ("indirect", "Gold rises when real rates fall, which also lifts long-duration growth stocks."),
    ("SILVER", "XLB"): ("indirect", "Silver is a by-product metal for diversified miners."),
    ("SILVER", "XLK"): ("indirect", "Silver is used in electronics and solar panels."),
    ("SILVER", "XLI"): ("indirect", "About half of silver demand is industrial."),
    ("CORN", "XLP"): ("indirect", "Corn is an input for packaged food, beverages (sweeteners) and animal feed."),
    ("CORN", "XLB"): ("indirect", "Crop prices drive farmer spending on fertilizer and seed (CF, Mosaic, Corteva)."),
    ("CORN", "XLI"): ("indirect", "Farm income drives demand for agricultural machinery (Deere)."),
    ("CORN", "XLE"): ("indirect", "About a third of U.S. corn goes into ethanol blended with gasoline."),
    ("WHEAT", "XLP"): ("indirect", "Wheat is an input cost for bakers, cereal makers and food processors."),
    ("WHEAT", "XLB"): ("indirect", "Crop prices drive fertilizer demand."),
    ("WHEAT", "XLY"): ("indirect", "Food-input inflation squeezes restaurant margins."),
    ("SOYBEANS", "XLP"): ("indirect", "Soybean oil and meal are inputs for food processors and meat producers."),
    ("SOYBEANS", "XLB"): ("indirect", "Crop prices drive fertilizer and crop-chemical demand."),
    ("SOYBEANS", "XLI"): ("indirect", "Farm income drives machinery demand."),
}

# Analysis settings per sampling frequency
FREQ = {
    "D": dict(label="Daily",   max_lag=10, ccf_lag=20, reg_lags=5, roll_window=252, roll_step=63, min_train=750, refit=21, min_obs=250),
    "W": dict(label="Weekly",  max_lag=6,  ccf_lag=8,  reg_lags=4, roll_window=104, roll_step=13, min_train=208, refit=4,  min_obs=104),
    "M": dict(label="Monthly", max_lag=4,  ccf_lag=6,  reg_lags=2, roll_window=60,  roll_step=3,  min_train=72,  refit=1,  min_obs=60),
}
TARGETS = {
    "raw":    "Sector return",
    "excess": "Sector return minus S&P 500",
}
SUBPERIODS = [
    ("1998-2003", "1998-01-01", "2003-12-31"),
    ("2004-2008", "2004-01-01", "2008-12-31"),
    ("2009-2013", "2009-01-01", "2013-12-31"),
    ("2014-2018", "2014-01-01", "2018-12-31"),
    ("2019-2022", "2019-01-01", "2022-12-31"),
    ("2023-now",  "2023-01-01", "2100-01-01"),
]


def all_series():
    """id -> metadata for every series in the database."""
    out = {}
    for k, v in COMMODITIES.items():
        out[k] = dict(v, kind="commodity", source="yahoo", transform="logret")
    for k, v in SECTORS.items():
        out[k] = dict(v, kind="sector", source="yahoo", ticker=k, transform="logret", name=v["name"] + " (" + k + ")")
    for k, v in CONTROLS.items():
        out[k] = dict(v, kind="control")
    for k, v in REFERENCE.items():
        out[k] = dict(v, kind="reference")
    return out
