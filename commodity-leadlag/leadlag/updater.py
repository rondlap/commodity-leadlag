"""Keep the platform's data current without ever breaking it.

A scheduled GitHub job (.github/workflows/refresh-data.yml, running leadlag/refresh.py) rebuilds the
research database after each U.S. trading day and publishes it as a release file. The app calls
`ensure_latest()`: at most every few hours it downloads that file, checks it thoroughly, and only
then swaps it in. Anything unexpected (no network, a half-downloaded file, a database with missing
series or older data) leaves the last good copy in place, so the worst case is slightly old data.

Datasets the app can show
    latest     data/live/leadlag.db if it exists and passes the checks, else the bundled copy
    snapshot   data/snapshot_2026-11-25.db, frozen: the numbers quoted in the written report
"""
import json
import os
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import config as C

CHECK_EVERY = 3 * 3600          # seconds between download attempts
_lock = threading.Lock()
REQUIRED_TABLES = ("returns", "prices", "meta", "series", "pair_summary", "model_summary",
                   "network_edges", "robust_summary", "opec_robust")


def db_info(path) -> dict | None:
    """Basic facts about a database, or None if it is unreadable."""
    try:
        con = sqlite3.connect(f"file:{os.fspath(path)}?mode=ro", uri=True, timeout=5)
        try:
            tables = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
            meta = dict(con.execute("select key, value from meta").fetchall()) if "meta" in tables else {}
            n_pairs = con.execute("select count(*) from pair_summary").fetchone()[0] if "pair_summary" in tables else 0
            series = dict(con.execute("select series_id, last_date from series").fetchall()) if "series" in tables else {}
        finally:
            con.close()
        return dict(tables=tables, meta=meta, n_pairs=n_pairs, series=series)
    except Exception:
        return None


def validate(path, previous: dict | None = None) -> tuple[bool, list]:
    """Is this database complete and at least as current as the previous one?"""
    info = db_info(path)
    if not info:
        return False, ["database cannot be opened"]
    problems = []
    missing = [t for t in REQUIRED_TABLES if t not in info["tables"]]
    if missing:
        problems.append(f"missing tables: {', '.join(missing)}")
    m = info["meta"]
    if m.get("demo") == "1":
        problems.append("demo data")
    last = m.get("last_date", "")
    if not last:
        problems.append("no last date")
    expected_pairs = len(C.FREQ) * len(C.TARGETS) * len(C.COMMODITIES) * len(C.SECTORS)
    if info["n_pairs"] < 0.95 * expected_pairs:
        problems.append(f"only {info['n_pairs']} of {expected_pairs} pair results")
    core = list(C.COMMODITIES) + list(C.SECTORS) + ["SPX"]
    stale = [s for s in core if not info["series"].get(s) or (last and info["series"][s] < _minus_days(last, 10))]
    if stale:
        problems.append(f"core series missing or stale: {', '.join(stale)}")
    if previous:
        pm = previous.get("meta", {})
        if last and pm.get("last_date") and last < pm["last_date"]:
            problems.append(f"older than the current data ({last} < {pm['last_date']})")
        if pm.get("calendar_days") and m.get("calendar_days") and int(m["calendar_days"]) < int(pm["calendar_days"]):
            problems.append("fewer trading days than the current data")
    return (not problems), problems


def _minus_days(d: str, n: int) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(d) - timedelta(days=n)).isoformat()


def _status_path() -> Path:
    return C.LIVE_DB.parent / "status.json"


def status() -> dict:
    try:
        return json.loads(_status_path().read_text())
    except Exception:
        return {}


def _write_status(**kw):
    s = status()
    s.update(kw)
    try:
        _status_path().parent.mkdir(parents=True, exist_ok=True)
        _status_path().write_text(json.dumps(s, indent=1))
    except Exception:
        pass


def latest_path() -> Path:
    """The best available 'latest' database."""
    if C.LIVE_DB.exists():
        live, bund = db_info(C.LIVE_DB), db_info(C.BUNDLED_DB)
        if live and validate(C.LIVE_DB)[0]:
            if not bund or live["meta"].get("last_date", "") >= bund["meta"].get("last_date", ""):
                return C.LIVE_DB
    return C.BUNDLED_DB


def ensure_latest(force: bool = False, timeout: float = 25.0) -> dict:
    """Download and swap in the published database when it is newer and passes every check.
    Never raises. Returns the status record."""
    if os.environ.get("LEADLAG_NO_UPDATE") == "1":
        return status()
    st = status()
    if not force and time.time() - st.get("checked_at", 0) < CHECK_EVERY:
        return st
    if not _lock.acquire(blocking=False):
        return st
    try:
        import requests
        _write_status(checked_at=time.time())
        C.LIVE_DB.parent.mkdir(parents=True, exist_ok=True)
        tmp = C.LIVE_DB.with_suffix(".download")
        current = db_info(latest_path())
        try:
            with requests.get(C.LATEST_DB_URL, stream=True, timeout=(8, timeout)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
        except Exception as exc:
            _write_status(last_error=f"download failed: {exc.__class__.__name__}")
            tmp.unlink(missing_ok=True)
            return status()
        ok, problems = validate(tmp, current)
        new = db_info(tmp) if ok else None
        if not ok:
            _write_status(last_error="; ".join(problems))
            tmp.unlink(missing_ok=True)
            return status()
        if current and new["meta"].get("last_date") == current["meta"].get("last_date") and \
                new["meta"].get("built_at") == current["meta"].get("built_at") and C.LIVE_DB.exists():
            tmp.unlink(missing_ok=True)
            _write_status(last_error=None)
            return status()
        if C.LIVE_DB.exists():
            shutil.copy2(C.LIVE_DB, C.LIVE_DB.with_suffix(".previous.db"))
        os.replace(tmp, C.LIVE_DB)
        _write_status(updated_at=time.time(), last_date=new["meta"].get("last_date"),
                      built_at=new["meta"].get("built_at"), last_error=None)
        return status()
    except Exception as exc:  # never let an update problem reach the page
        _write_status(last_error=f"{exc.__class__.__name__}")
        return status()
    finally:
        _lock.release()


def describe(st: dict) -> str:
    if st.get("updated_at"):
        t = datetime.fromtimestamp(st["updated_at"], timezone.utc).strftime("%d %b %Y %H:%M UTC")
        return f"updated automatically {t}"
    return "bundled copy"
