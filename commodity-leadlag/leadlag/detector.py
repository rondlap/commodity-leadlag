"""Lead-lag detector: fit the model to one pair, to your own data, or to every pair.

    python -m leadlag.detector pair WTI XLE                 one pair from the database (full report)
    python -m leadlag.detector pair WTI XLE --freq W --target excess --boot 1000
    python -m leadlag.detector csv prices.csv --x A --y B   your own file (date column + price columns)
    python -m leadlag.detector csv rets.csv --x A --y B --returns --controls MKT
    python -m leadlag.detector scan                         every commodity-sector pair -> database
    python -m leadlag.detector network                      who-leads-whom ranking across all series

Reports are printed and, with --out DIR, saved as text plus CSV tables.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import model as M
from . import robust as R
from . import stats as S

UNIT = {"D": "day", "W": "week", "M": "month"}


def spec_for(freq: str = "D", n_boot: int = 300, seed: int = 0, **kw) -> M.ModelSpec:
    """Model settings matched to the platform's sampling frequencies."""
    f = C.FREQ[freq]
    base = dict(max_lag=f["max_lag"], n_boot=n_boot, seed=seed, min_train=f["min_train"], refit=f["refit"],
                tvp_block=5 if freq == "D" else 1, unit=UNIT[freq])
    base.update(kw)
    return M.ModelSpec(**base)


def crosschecks(x: pd.Series, y: pd.Series, max_lag: int, n_surr: int = 500, seed: int = 0) -> dict:
    return dict(surrogate=R.surrogate_ccf_test(x, y, max_lag, n_surr, seed=seed), spectral=R.coherence_phase(x, y))


def crosscheck_text(cc: dict, unit: str = "period") -> str:
    out = ["", "14. MODEL-FREE CROSS-CHECKS", "-" * 92]
    s = cc.get("surrogate")
    if s:
        out.append(f"   Surrogate cross-correlation test ({s['n_surr']} random-sign surrogates, series pre-whitened):")
        out.append(f"     x leads y: largest correlation {s['lead_corr']:+.4f} at lag {s['lead_lag']}, p = {s['p_lead']:.3f}"
                   f"      y leads x: {s['follow_corr']:+.4f} at lag {-s['follow_lag']}, p = {s['p_follow']:.3f}")
        out.append(f"     asymmetry (lead minus follow strength) = {s['asymmetry']:+.5f}, p = {s['p_asymmetry']:.3f}")
    sp = cc.get("spectral")
    if sp is not None and len(sp["bands"]):
        out.append(f"   Coherence and phase by cycle length ({unit}s); positive lead = x ahead:")
        out.append(f"     {'cycle':>10} {'coherence':>10} {'5% level':>9} {'lead':>8}")
        for r in sp["bands"].itertuples():
            out.append(f"     {r.band:>10} {r.coherence:>10.3f} {r.threshold:>9.3f} {r.lead:>+8.2f}{'  *' if r.significant else ''}")
    return "\n".join(out)


def detect(x: pd.Series, y: pd.Series, controls: pd.DataFrame | None = None, spec: M.ModelSpec | None = None,
           x_name=None, y_name=None, n_surr: int = 500):
    """Fit the model and run the cross-checks. Returns (result, crosschecks)."""
    spec = spec or M.ModelSpec()
    res = M.fit(x, y, controls, spec, x_name, y_name)
    return res, crosschecks(x, y, spec.max_lag, n_surr, spec.seed)


def full_report(res: M.LeadLagResult, cc: dict | None = None) -> str:
    return res.summary() + ("\n" + crosscheck_text(cc, res.spec.unit) if cc else "")


def save_report(res: M.LeadLagResult, cc: dict | None, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{res.x_name}_{res.y_name}".replace("/", "-").replace(" ", "_")
    (out / f"{stem}_report.txt").write_text(full_report(res, cc))
    res.coef.to_csv(out / f"{stem}_coefficients.csv", index=False)
    h = np.arange(res.irf["horizon"] + 1)
    irf = pd.DataFrame({"horizon": h})
    for key in ("xy", "yx"):
        for k in ("total", "total_lo", "total_hi", "pure", "pure_lo", "pure_hi"):
            if k in res.irf[key]:
                irf[f"{key}_{k}"] = res.irf[key][k]
    irf.to_csv(out / f"{stem}_impulse_responses.csv", index=False)
    if res.tvp:
        res.tvp["path"].to_csv(out / f"{stem}_time_varying_lead.csv")
    pd.DataFrame([res.row()]).to_csv(out / f"{stem}_summary.csv", index=False)
    return out / f"{stem}_report.txt"


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------
def load_csv(path, returns: bool = False, date_col: str | None = None) -> pd.DataFrame:
    """A CSV with one date column and one column per series -> returns table.
    Prices are converted to log returns unless `returns` is set."""
    df = pd.read_csv(path)
    dc = date_col or next((c for c in df.columns if c.lower() in ("date", "time", "datetime", "timestamp")), df.columns[0])
    df[dc] = pd.to_datetime(df[dc], errors="coerce")
    df = df.dropna(subset=[dc]).set_index(dc).sort_index()
    df = df[~df.index.duplicated(keep="last")].apply(pd.to_numeric, errors="coerce")
    if returns:
        return df
    return np.log(df.where(df > 0)).diff()


def db_pair(commodity: str, sector: str, freq="D", target="raw", use_controls=True, mask_rolls=True, db_path=C.DB_PATH):
    from . import data as D
    from . import pipeline as P
    rd = S.aggregate(D.load_returns(db_path, mask_rolls=mask_rolls), freq)
    for s in (commodity, sector):
        if s not in rd.columns:
            raise SystemExit(f"'{s}' is not in the database. Available: {', '.join(rd.columns)}")
    y = P.target_series(rd, sector, target) if sector in C.SECTORS else rd[sector]
    return rd[commodity], y, (P.controls_frame(rd) if use_controls else None)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m leadlag.detector", description="Lead-lag detection model")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pair", help="one pair from the research database")
    a.add_argument("x"), a.add_argument("y")
    a.add_argument("--freq", choices=list(C.FREQ), default="D")
    a.add_argument("--target", choices=list(C.TARGETS), default="raw")
    a.add_argument("--no-controls", action="store_true")
    a.add_argument("--no-mask", action="store_true", help="keep futures roll days")
    b = sub.add_parser("csv", help="your own data file")
    b.add_argument("path")
    b.add_argument("--x", required=True), b.add_argument("--y", required=True)
    b.add_argument("--returns", action="store_true", help="columns already hold returns, not prices")
    b.add_argument("--controls", default="", help="comma-separated control columns")
    b.add_argument("--date-col", default=None)
    b.add_argument("--unit", default="period")
    for q in (a, b):
        q.add_argument("--max-lag", type=int, default=None)
        q.add_argument("--ic", choices=["aic", "bic", "hq"], default="aic")
        q.add_argument("--boot", type=int, default=500)
        q.add_argument("--seed", type=int, default=0)
        q.add_argument("--out", default=None, help="directory for the report and CSV tables")
    c = sub.add_parser("scan", help="fit the model to every commodity-sector pair")
    c.add_argument("--boot", type=int, default=200)
    c.add_argument("--sims", type=int, default=40)
    sub.add_parser("network", help="lead-lag ranking across all series")
    args = ap.parse_args(argv)
    warnings.simplefilter("ignore")

    if args.cmd == "pair":
        x, y, ctrl = db_pair(args.x, args.y, args.freq, args.target, not args.no_controls, not args.no_mask)
        kw = dict(ic=args.ic)
        if args.max_lag:
            kw["max_lag"] = args.max_lag
        res, cc = detect(x, y, ctrl, spec_for(args.freq, args.boot, args.seed, **kw), args.x, args.y)
    elif args.cmd == "csv":
        r = load_csv(args.path, args.returns, args.date_col)
        for col in (args.x, args.y):
            if col not in r.columns:
                raise SystemExit(f"column '{col}' not found. Columns: {', '.join(map(str, r.columns))}")
        cols = [c for c in args.controls.split(",") if c]
        spec = M.ModelSpec(max_lag=args.max_lag or 10, ic=args.ic, n_boot=args.boot, seed=args.seed, unit=args.unit)
        res, cc = detect(r[args.x], r[args.y], r[cols] if cols else None, spec, args.x, args.y)
    elif args.cmd == "scan":
        from . import pipeline as P
        P.run_model_scan(C.DB_PATH, n_boot=args.boot, n_sims=args.sims)
        return 0
    else:
        from . import data as D
        from . import pipeline as P
        P.run_network(C.DB_PATH)
        nodes = D.read_table("network_nodes")
        print(nodes[nodes["setting"] == "market-adjusted"].drop(columns=["setting"]).round(4).to_string(index=False))
        return 0
    print(full_report(res, cc))
    if args.out:
        print(f"\nsaved: {save_report(res, cc, args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
