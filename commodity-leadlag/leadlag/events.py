"""Scheduled catalysts: how fast does a sector absorb commodity news?

Calendars
    EIA_PETROLEUM  Weekly Petroleum Status Report. Rule: Wednesday, or Thursday
                   in a week with a market holiday on Monday-Wednesday.
    EIA_NATGAS     Weekly Natural Gas Storage Report. Rule: Thursday, or the
                   next trading day if Thursday is a holiday.
    WASDE          USDA supply/demand report. Dates from events/wasde_dates.csv
                   (every release 2000-2026, from USDA's ESMIS archive).
    OPEC           Landmark OPEC / OPEC+ decisions from events/opec_meetings.csv.
The two EIA calendars are rule-based approximations; the two CSV files are
editable lists - add rows to extend coverage. A date that falls on a
non-trading day is moved to the next trading day.
"""
import numpy as np
import pandas as pd

from . import config as C
from .stats import nw_lags, ols

EVENT_TYPES = {
    "EIA_PETROLEUM": dict(name="EIA weekly petroleum report", commodities=["WTI", "BRENT", "GASOLINE"], source="rule"),
    "EIA_NATGAS": dict(name="EIA weekly gas storage report", commodities=["NATGAS"], source="rule"),
    "WASDE": dict(name="USDA WASDE report", commodities=["CORN", "WHEAT", "SOYBEANS"], source="wasde_dates.csv"),
    "OPEC": dict(name="OPEC / OPEC+ decisions", commodities=["WTI", "BRENT"], source="opec_meetings.csv"),
}


def _weekly(cal: pd.DatetimeIndex, weekday: int, shift_if_holiday_before: bool) -> pd.DatetimeIndex:
    cal = pd.DatetimeIndex(cal)
    calset = set(cal)
    out = []
    monday = (cal[0] - pd.Timedelta(days=cal[0].weekday())).normalize()
    while monday <= cal[-1]:
        target = monday + pd.Timedelta(days=weekday)
        if shift_if_holiday_before:
            if any((monday + pd.Timedelta(days=d)) not in calset for d in range(0, weekday + 1)):
                target = target + pd.Timedelta(days=1)
        for _ in range(4):
            if target in calset:
                out.append(target)
                break
            target = target + pd.Timedelta(days=1)
        monday += pd.Timedelta(days=7)
    return pd.DatetimeIndex(sorted(set(out)))


def _from_csv(fname: str, cal: pd.DatetimeIndex) -> pd.DatetimeIndex:
    path = C.EVENTS_DIR / fname
    if not path.exists():
        return pd.DatetimeIndex([])
    d = pd.to_datetime(pd.read_csv(path)["date"], errors="coerce").dropna()
    cal = pd.DatetimeIndex(cal)
    pos = cal.searchsorted(d.to_numpy())
    pos = pos[pos < len(cal)]
    return pd.DatetimeIndex(sorted(set(cal[pos])))


def event_flags(cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Boolean table: one column per event type, True on (mapped) event days."""
    cal = pd.DatetimeIndex(cal)
    f = pd.DataFrame(False, index=cal, columns=list(EVENT_TYPES))
    f.loc[_weekly(cal, 2, True), "EIA_PETROLEUM"] = True
    f.loc[_weekly(cal, 3, False), "EIA_NATGAS"] = True
    f.loc[_from_csv("wasde_dates.csv", cal), "WASDE"] = True
    f.loc[_from_csv("opec_meetings.csv", cal), "OPEC"] = True
    return f


def events_for(commodity: str):
    return [k for k, v in EVENT_TYPES.items() if commodity in v["commodities"]]


def local_projection(y: pd.Series, x: pd.Series, e: pd.Series, horizons=5) -> pd.DataFrame:
    """Sector response h days after a commodity move, on event vs ordinary days.

    For each horizon h:  y_{t+h} = a + d*E_t + b*x_t + c*(x_t*E_t) + error
    b is the response to an ordinary-day commodity move, b + c the response to
    an event-day move. h = 0 is the same-day reaction; h >= 1 is what is left
    for later days (delayed reaction).
    """
    e = e.reindex(x.index).fillna(False).astype(float)
    rows = []
    cum_y = pd.Series(0.0, index=y.index)
    for h in range(0, horizons + 1):
        yh = y.shift(-h)
        if h >= 1:
            cum_y = cum_y + yh
        for kind, dep in (("day", yh), ("drift", cum_y if h >= 1 else None)):
            if dep is None:
                continue
            df = pd.concat([dep.rename("y"), x.rename("x"), e.rename("e")], axis=1).dropna()
            if len(df) < 100 or df["e"].sum() < 15:
                continue
            xa = np.column_stack([np.ones(len(df)), df["e"], df["x"], df["x"] * df["e"]])
            res = ols(df["y"].to_numpy(), xa, hac_lags=nw_lags(len(df)))
            b, c = res["beta"][2], res["beta"][3]
            cov = res["cov"]
            se_b = float(np.sqrt(max(cov[2, 2], 0)))
            se_e = float(np.sqrt(max(cov[2, 2] + cov[3, 3] + 2 * cov[2, 3], 0)))
            rows.append(dict(h=h, kind=kind, b_normal=float(b), se_normal=se_b, b_event=float(b + c), se_event=se_e,
                             p_diff=float(res["p"][3]), n=len(df), n_events=int(df["e"].sum())))
    return pd.DataFrame(rows)


def event_day_summary(x: pd.Series, e: pd.Series) -> dict:
    """Are commodity moves larger on event days?"""
    e = e.reindex(x.index).fillna(False).astype(bool)
    xe, xn = x[e].dropna(), x[~e].dropna()
    if len(xe) < 5 or len(xn) < 5:
        return dict(n_events=len(xe), abs_event=np.nan, abs_normal=np.nan, ratio=np.nan)
    return dict(n_events=len(xe), abs_event=float(xe.abs().mean()), abs_normal=float(xn.abs().mean()),
                ratio=float(xe.abs().mean() / xn.abs().mean()))
