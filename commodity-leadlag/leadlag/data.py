"""Research database: download, clean, align and store every series.

Storage is a single SQLite file (data/leadlag.db):
    raw           long table of everything exactly as downloaded
    prices        cleaned levels on the common trading calendar (wide)
    returns       log returns / first differences (wide)
    roll_flags    1 on days where a futures series switches contract (wide)
    series        one row of metadata per series
    cleaning_log  every cleaning step and how many observations it touched
    meta          key/value facts about the build
"""
from __future__ import annotations

import io
import sqlite3
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C


# --------------------------------------------------------------------------
# Downloaders
# --------------------------------------------------------------------------
def fetch_yahoo(ticker: str, start: str = C.START) -> pd.Series:
    """Daily closes from Yahoo Finance, adjusted for splits and dividends."""
    import yfinance as yf

    err = None
    for attempt in range(3):
        try:
            df = yf.Ticker(ticker).history(start=start, interval="1d", auto_adjust=True, actions=False)
            if df is not None and len(df):
                s = df["Close"].astype(float)
                idx = pd.DatetimeIndex(s.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                s.index = idx.normalize()
                s = s[~s.index.duplicated(keep="last")].dropna()
                s.name = ticker
                return s
            err = RuntimeError("empty response")
        except Exception as exc:  # network hiccup or rate limit
            err = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Yahoo download failed for {ticker}: {err}")


def fetch_fred(series_id: str, start: str = C.START) -> pd.Series:
    """A FRED series. A CSV saved by hand in data/manual/<SERIES_ID>.csv (the file
    the FRED website's Download > CSV button gives) is used first; otherwise
    the public CSV endpoint is tried (no API key needed)."""
    import os
    manual = C.DATA_DIR / "manual" / f"{series_id}.csv"
    online_first = os.environ.get("LEADLAG_ONLINE_FIRST") == "1"
    if online_first:
        try:
            return _fetch_fred_online(series_id, start)
        except Exception:
            pass                      # fall back to the hand-saved file below
    if manual.exists():
        df = pd.read_csv(manual, na_values=["."])
        df = df.iloc[:, :2]
        df.columns = ["date", "value"]
        s = pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(),
                      index=pd.to_datetime(df["date"], errors="coerce"), name=series_id)
        s = s[s.index.notna()].dropna().sort_index()
        s = s[s.index >= pd.Timestamp(start)]
        if len(s):
            return s
    return _fetch_fred_online(series_id, start)


def _fetch_fred_online(series_id: str, start: str = C.START) -> pd.Series:
    import requests

    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start}"
    err = None
    for attempt in range(2):
        try:
            r = requests.get(url, timeout=(8, 20), headers={
                "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
                "Accept": "text/csv,*/*"})
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text), na_values=["."])
            df.columns = ["date", "value"]
            s = pd.Series(pd.to_numeric(df["value"], errors="coerce").to_numpy(),
                          index=pd.to_datetime(df["date"]), name=series_id).dropna()
            if len(s):
                return s
            err = RuntimeError("empty response")
        except Exception as exc:
            err = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"FRED download failed for {series_id}: {err}")


def nber_recessions() -> pd.Series:
    """Monthly recession flag from the published NBER dates, in FRED's USREC
    convention (1 from the month after the peak through the trough month)."""
    months = pd.date_range(C.START, pd.Timestamp.today().normalize(), freq="MS")
    s = pd.Series(0.0, index=months, name="USREC")
    for a, b in (("2001-04-01", "2001-11-01"), ("2008-01-01", "2009-06-01"), ("2020-03-01", "2020-04-01")):
        s.loc[a:b] = 1.0
    return s


# --------------------------------------------------------------------------
# Futures roll calendar
# --------------------------------------------------------------------------
def roll_days(rule: str | None, cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Trading days on which a continuous front-month series switches contract.

    The return computed on such a day compares the price of the NEW contract
    with yesterday's price of the OLD one, so it contains the calendar spread
    as well as genuine news. Rules follow the exchange's last-trading-day
    conventions and are approximations (exchange holidays can shift a date by
    a day):
        cl         WTI: 3 business days before the 25th of each month
        ng         Henry Hub gas: 3rd-last business day of each month
        month_end  Brent / RBOB: last business day of each month
        grain_cw   corn, wheat: business day before the 15th of Mar May Jul Sep Dec
        grain_s    soybeans: business day before the 15th of Jan Mar May Jul Aug Sep Nov
    The flagged day is the first trading day AFTER the last trading day.
    """
    if not rule:
        return pd.DatetimeIndex([])
    cal = pd.DatetimeIndex(cal)
    months = pd.period_range(cal[0], cal[-1], freq="M")
    pos_of = pd.Series(np.arange(len(cal)), index=cal)
    out = []
    for m in months:
        days = cal[(cal >= m.start_time) & (cal <= m.end_time)]
        if len(days) < 5:
            continue
        ltd = None
        if rule == "cl":
            before = days[days < m.start_time + pd.Timedelta(days=24)]  # strictly before the 25th
            anchor_ok = (m.start_time + pd.Timedelta(days=24)) in pos_of.index
            k = 3 if anchor_ok else 4
            if len(before) >= k:
                ltd = before[-k]
        elif rule == "ng":
            ltd = days[-3]
        elif rule == "month_end":
            ltd = days[-1]
        elif rule in ("grain_cw", "grain_s"):
            contract_months = (3, 5, 7, 9, 12) if rule == "grain_cw" else (1, 3, 5, 7, 8, 9, 11)
            if m.month in contract_months:
                before = days[days < m.start_time + pd.Timedelta(days=14)]
                if len(before):
                    ltd = before[-1]
        if ltd is None:
            continue
        p = int(pos_of[ltd]) + 1
        if p < len(cal):
            out.append(cal[p])
    return pd.DatetimeIndex(out)


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
def clean(raw: dict[str, pd.Series], log: list) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Align everything to the U.S. equity trading calendar and compute returns."""
    meta = C.all_series()
    if "SPX" not in raw:
        raise RuntimeError("S&P 500 series is required to define the trading calendar")
    cal = pd.DatetimeIndex(raw["SPX"].index).sort_values()
    cal = cal[cal >= pd.Timestamp(C.START)]
    prices = pd.DataFrame(index=cal)
    for sid, s in raw.items():
        s = s.sort_index()
        off = int((~s.index.isin(cal)).sum())
        if sid == "USREC":  # monthly flag -> carry forward through each month
            prices[sid] = s.reindex(cal.union(s.index)).ffill().reindex(cal)
            continue
        if off:
            log.append(("drop_off_calendar", sid, "observations on days U.S. equities were closed", off))
        a = s.reindex(cal)
        fv, lv = a.first_valid_index(), a.last_valid_index()
        if fv is None:
            continue
        limit = 5 if meta[sid]["source"] == "fred" else 2
        inside = (a.index >= fv) & (a.index <= lv)
        gaps = int((a.isna() & inside).sum())
        a = a.ffill(limit=limit).where(inside)
        left = int((a.isna() & inside).sum())
        if gaps:
            log.append(("forward_fill", sid, f"missing on trading days, carried forward (max {limit} days)", gaps - left))
        if left:
            log.append(("unfilled_gap", sid, "gaps longer than the fill limit left empty", left))
        prices[sid] = a
    returns = pd.DataFrame(index=cal)
    for sid in prices.columns:
        tr = meta[sid]["transform"]
        p = prices[sid]
        if tr == "logret":
            bad = int((p <= 0).sum())
            if bad:
                log.append(("non_positive_price", sid, "price <= 0: log return undefined, set to missing", bad))
            pp = p.where(p > 0)
            returns[sid] = np.log(pp).diff()
        elif tr == "diff":
            returns[sid] = p.diff()
    flags = pd.DataFrame(0, index=cal, columns=list(C.COMMODITIES))
    for cid, m in C.COMMODITIES.items():
        if cid not in prices.columns:
            continue
        rd = roll_days(m["roll"], cal)
        fv = prices[cid].first_valid_index()
        rd = rd[rd >= fv] if fv is not None else rd[:0]
        flags.loc[rd, cid] = 1
        if len(rd):
            log.append(("roll_flag", cid, f"contract-switch days flagged (rule '{m['roll']}')", len(rd)))
        else:
            log.append(("roll_flag", cid, "not flagged: Yahoo's roll schedule for this series is undocumented and the spread between adjacent contracts is small", 0))
    return prices, returns, flags


# --------------------------------------------------------------------------
# Build and store
# --------------------------------------------------------------------------
def _wide_to_sql(df: pd.DataFrame, name: str, con):
    out = df.copy()
    out.insert(0, "date", out.index.strftime("%Y-%m-%d"))
    out.to_sql(name, con, if_exists="replace", index=False)


def store(raw, prices, returns, flags, log, status, con, demo=False):
    meta = C.all_series()
    long = []
    for sid, s in raw.items():
        long.append(pd.DataFrame(dict(series_id=sid, date=s.index.strftime("%Y-%m-%d"), value=s.to_numpy(float))))
    pd.concat(long).to_sql("raw", con, if_exists="replace", index=False)
    _wide_to_sql(prices, "prices", con)
    _wide_to_sql(returns, "returns", con)
    _wide_to_sql(flags, "roll_flags", con)
    rows = []
    for sid, m in meta.items():
        p = prices[sid].dropna() if sid in prices.columns else pd.Series(dtype=float)
        rows.append(dict(series_id=sid, name=m["name"], kind=m["kind"], source=m["source"],
                         ticker=m["ticker"], transform=m["transform"], grp=m.get("group", ""),
                         first_date=p.index[0].strftime("%Y-%m-%d") if len(p) else None,
                         last_date=p.index[-1].strftime("%Y-%m-%d") if len(p) else None,
                         n_obs=int(len(p)), status=status.get(sid, "missing")))
    pd.DataFrame(rows).to_sql("series", con, if_exists="replace", index=False)
    pd.DataFrame(log, columns=["step", "series_id", "detail", "count"]).to_sql("cleaning_log", con, if_exists="replace", index=False)
    kv = dict(built_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
              demo="1" if demo else "0", start=C.START,
              calendar_days=str(len(prices)), last_date=prices.index[-1].strftime("%Y-%m-%d"))
    pd.DataFrame(dict(key=list(kv), value=list(kv.values()))).to_sql("meta", con, if_exists="replace", index=False)
    con.commit()


def build_database(db_path=C.DB_PATH, progress=print) -> dict:
    """Download every series, clean, and write the SQLite database."""
    meta = C.all_series()
    raw, status = {}, {}
    fred_down = False
    for i, (sid, m) in enumerate(meta.items(), 1):
        progress(f"[{i}/{len(meta)}] downloading {sid} ({m['source']}: {m['ticker']})")
        try:
            manual_file = C.DATA_DIR / "manual" / f"{m['ticker']}.csv"
            if m["source"] == "fred" and fred_down and not manual_file.exists():
                raise RuntimeError("FRED not responding (skipped after an earlier timeout)")
            raw[sid] = fetch_yahoo(m["ticker"]) if m["source"] == "yahoo" else fetch_fred(m["ticker"])
            status[sid] = "ok"
        except Exception as exc:
            if m["source"] == "fred":
                fred_down = True
            fb = m.get("fred_fallback")
            if fb and not fred_down:
                try:
                    raw[sid] = fetch_fred(fb)
                    status[sid] = f"ok (FRED fallback {fb})"
                    continue
                except Exception:
                    pass
            yb = m.get("yahoo_fallback")
            if yb:
                try:
                    raw[sid] = fetch_yahoo(yb)
                    status[sid] = f"ok (Yahoo fallback {yb})"
                    progress(f"    FRED unavailable, used Yahoo {yb} instead")
                    continue
                except Exception:
                    pass
            if sid == "USREC":
                raw[sid] = nber_recessions()
                status[sid] = "ok (built-in NBER dates)"
                progress("    FRED unavailable, used built-in NBER recession dates")
                continue
            status[sid] = f"failed: {exc}"[:200]
            progress(f"    ! {status[sid]}")
        time.sleep(0.4)
    got_sectors = [s for s in C.SECTORS if s in raw]
    got_comms = [s for s in C.COMMODITIES if s in raw]
    if "SPX" not in raw or len(got_sectors) < 3 or len(got_comms) < 3:
        raise RuntimeError("Too few series downloaded to build the database "
                           f"(S&P 500: {'SPX' in raw}, sectors: {len(got_sectors)}, commodities: {len(got_comms)}). "
                           "Check the internet connection and try again.")
    log: list = []
    prices, returns, flags = clean(raw, log)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        store(raw, prices, returns, flags, log, status, con)
    finally:
        con.close()
    progress(f"database written: {db_path}  ({len(prices)} trading days, {len(raw)} series)")
    return status


# --------------------------------------------------------------------------
# Readers
# --------------------------------------------------------------------------
def _read_wide(name, db_path=C.DB_PATH) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    try:
        df = pd.read_sql(f'SELECT * FROM "{name}"', con)
    finally:
        con.close()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def read_table(name, db_path=C.DB_PATH) -> pd.DataFrame:
    con = sqlite3.connect(db_path)
    try:
        return pd.read_sql(f'SELECT * FROM "{name}"', con)
    finally:
        con.close()


def has_table(name, db_path=C.DB_PATH) -> bool:
    if not db_path.exists():
        return False
    con = sqlite3.connect(db_path)
    try:
        return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None
    finally:
        con.close()


def load_prices(db_path=C.DB_PATH):
    return _read_wide("prices", db_path)


def load_roll_flags(db_path=C.DB_PATH):
    return _read_wide("roll_flags", db_path).fillna(0).astype(int)


def load_returns(db_path=C.DB_PATH, mask_rolls=True) -> pd.DataFrame:
    """Returns table. With mask_rolls, futures returns on contract-switch days are set to missing."""
    r = _read_wide("returns", db_path)
    if mask_rolls:
        f = load_roll_flags(db_path)
        for c in f.columns:
            if c in r.columns:
                r[c] = r[c].where(f[c].reindex(r.index).fillna(0) == 0)
    return r


def load_meta(db_path=C.DB_PATH) -> dict:
    t = read_table("meta", db_path)
    return dict(zip(t["key"], t["value"]))


def write_table(df: pd.DataFrame, name: str, db_path=C.DB_PATH):
    con = sqlite3.connect(db_path)
    try:
        df.to_sql(name, con, if_exists="replace", index=False)
        con.commit()
    finally:
        con.close()
