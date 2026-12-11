"""Offline DEMO database: simulated prices with a few planted lead-lag links.

Used only when real data cannot be downloaded, and by the self-test. The app
shows a clear banner whenever the database was built from this module.
"""
import sqlite3

import numpy as np
import pandas as pd

from . import config as C
from .data import clean, store

PLANTED = {  # (commodity, sector): (lag in days, strength) -- known answers for the demo
    ("WTI", "XLI"): (1, -0.06),
    ("COPPER", "XLB"): (2, 0.08),
    ("NATGAS", "XLU"): (3, 0.05),
    ("CORN", "XLP"): (1, -0.04),
}
SAME_DAY = {("WTI", "XLE"): 0.45, ("BRENT", "XLE"): 0.40, ("COPPER", "XLB"): 0.25, ("GOLD", "XLB"): 0.12,
            ("NATGAS", "XLE"): 0.10, ("GASOLINE", "XLE"): 0.30}


def _vol_path(n, rng, base):
    v = np.empty(n)
    v[0] = base
    shocks = rng.standard_normal(n)
    for i in range(1, n):
        v[i] = base * 0.03 + 0.97 * v[i - 1] + 0.12 * base * abs(shocks[i - 1]) * 0.25
    return v


def build_demo_database(db_path=C.DB_PATH, seed=7, progress=print):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("1998-01-02", pd.Timestamp.today().normalize())
    n = len(cal)
    spx_r = _vol_path(n, rng, 0.011) * rng.standard_normal(n) + 0.0003
    rets = {"SPX": spx_r}
    vols = dict(WTI=0.024, BRENT=0.022, NATGAS=0.035, GASOLINE=0.025, COPPER=0.017, GOLD=0.011,
                SILVER=0.02, CORN=0.018, WHEAT=0.02, SOYBEANS=0.016)
    oil_common = rng.standard_normal(n)
    for cid, v in vols.items():
        z = rng.standard_normal(n)
        if cid in ("WTI", "BRENT", "GASOLINE"):
            z = 0.85 * oil_common + np.sqrt(1 - 0.85 ** 2) * z
        rets[cid] = _vol_path(n, rng, v) * z + 0.15 * v / 0.011 * 0.2 * spx_r
    for sid in C.SECTORS:
        beta = dict(XLU=0.6, XLP=0.6, XLV=0.8, XLK=1.2, XLF=1.2, XLE=1.0).get(sid, 1.0)
        r = beta * spx_r + 0.006 * rng.standard_normal(n)
        sd = 0.012
        for (c, s), b in SAME_DAY.items():
            if s == sid:
                r = r + b * sd / vols[c] * rets[c]
        for (c, s), (lag, b) in PLANTED.items():
            if s == sid:
                lagged = np.roll(rets[c], lag)
                lagged[:lag] = 0
                r = r + b * sd / vols[c] * lagged
        rets[sid] = r
    rets["DXY"] = 0.004 * rng.standard_normal(n) - 0.05 * rets["GOLD"]
    raw = {}
    for sid, r in rets.items():
        start = 100.0 if sid != "SPX" else 970.0
        raw[sid] = pd.Series(start * np.exp(np.cumsum(r)), index=cal)
    vix = np.empty(n)
    vix[0] = 20
    for i in range(1, n):
        vix[i] = max(9, vix[i - 1] + 0.03 * (19 - vix[i - 1]) - 120 * spx_r[i] + 0.4 * rng.standard_normal())
    raw["VIX"] = pd.Series(vix, index=cal)
    raw["UST10Y"] = pd.Series(np.clip(5 + np.cumsum(0.05 * rng.standard_normal(n)), 0.5, 9), index=cal)
    raw["UST2Y"] = pd.Series(np.clip(4.5 + np.cumsum(0.05 * rng.standard_normal(n)), 0.1, 9), index=cal)
    raw["WTI_SPOT"] = raw["WTI"] * np.exp(0.002 * rng.standard_normal(n))
    raw["NATGAS_SPOT"] = raw["NATGAS"] * np.exp(0.004 * rng.standard_normal(n))
    months = pd.date_range("1998-01-01", cal[-1], freq="MS")
    rec = pd.Series(0.0, index=months)
    for a, b in (("2001-04-01", "2001-11-01"), ("2008-01-01", "2009-06-01"), ("2020-03-01", "2020-04-01")):
        rec.loc[a:b] = 1.0
    raw["USREC"] = rec
    raw["XLRE"] = raw["XLRE"].loc["2015-10-08":]
    raw["XLC"] = raw["XLC"].loc["2018-06-19":]
    for sid in C.SECTORS:
        raw[sid] = raw[sid].loc["1998-12-22":]
    for cid in C.COMMODITIES:
        raw[cid] = raw[cid].loc["2000-08-23":]
    raw["BRENT"] = raw["BRENT"].loc["2007-07-30":]
    log = []
    prices, returns, flags = clean(raw, log)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        store(raw, prices, returns, flags, log, {k: "simulated (demo)" for k in raw}, con, demo=True)
    finally:
        con.close()
    progress(f"DEMO database written: {db_path}")
