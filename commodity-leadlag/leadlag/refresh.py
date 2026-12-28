"""Rebuild the whole research database from fresh downloads and check it before anyone sees it.

    python -m leadlag.refresh --out build/leadlag.db [--previous current.db] [--sims 200] [--boot 200]

Used by the scheduled GitHub job (.github/workflows/refresh-data.yml). It builds into a new file,
so the database the app is using is never touched. The exit code is 0 only if every check passes;
otherwise the job stops and the last good database stays published.

Checks
  1. every commodity, every sector ETF and the S&P 500 downloaded
  2. the new data is not older, and has no fewer trading days, than the previous database
  3. the WTI-XLE same-day correlation is in a sensible range (a broken download shows up here)
  4. the full pair scan, the model scan and the robustness tables are all present
  5. the statistical self-test passes
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--previous", default=None)
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--placebo", type=int, default=2000)
    a = ap.parse_args(argv)
    t0 = time.time()

    def say(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    import os
    os.environ["LEADLAG_ONLINE_FIRST"] = "1"      # fresh FRED data; hand-saved CSVs only as a fallback
    out = Path(a.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    C.DB_PATH.use(out)

    from . import data as D
    from . import pipeline as P
    from . import robustness as R
    from . import updater as U

    problems = []
    status = D.build_database(out, progress=say)
    core = list(C.COMMODITIES) + list(C.SECTORS) + ["SPX"]
    failed_core = [s for s in core if not str(status.get(s, "")).startswith("ok")]
    failed_other = [s for s, v in status.items() if s not in core and not str(v).startswith("ok")]
    if failed_core:
        problems.append(f"core series failed: {', '.join(failed_core)}")
    if failed_other:
        say(f"note: non-core series used a fallback or failed: {', '.join(failed_other)}")
    if problems:
        return finish(problems, say)

    ret = D.load_returns(out, mask_rolls=True)
    pair = ret[["WTI", "XLE"]].dropna()
    corr = float(pair.corr().iloc[0, 1])
    say(f"WTI-XLE same-day correlation {corr:.3f} over {len(pair)} days")
    if not 0.3 <= corr <= 0.8:
        problems.append(f"WTI-XLE correlation {corr:.3f} outside 0.3-0.8")
        return finish(problems, say)

    P.run_all(out, progress=say, n_sims=a.sims)
    P.run_model_scan(out, progress=say, n_boot=a.boot, n_sims=min(a.sims, 40))
    R.run(out, progress=say, n_placebo=a.placebo)

    previous = U.db_info(a.previous) if a.previous and Path(a.previous).exists() else None
    ok, why = U.validate(out, previous)
    problems += why
    test = subprocess.run([sys.executable, "-m", "leadlag.selftest"], capture_output=True, text=True,
                          env={**os.environ, "LEADLAG_DB": str(out)})
    fails = [ln for ln in test.stdout.splitlines() if ln.startswith("FAIL")]
    if test.returncode != 0 or fails:
        problems.append("self-test failed: " + "; ".join(fails[:5]))
    meta = D.load_meta(out)
    summary = dict(last_date=meta.get("last_date"), built_at=meta.get("built_at"), trading_days=meta.get("calendar_days"),
                   wti_xle_corr=round(corr, 3), fallbacks=failed_other, problems=problems)
    (out.parent / "refresh-summary.json").write_text(json.dumps(summary, indent=1))
    return finish(problems, say, summary)


def finish(problems, say, summary=None):
    if problems:
        for p in problems:
            say(f"CHECK FAILED: {p}")
        say("The new database was NOT published; the previous one stays in place.")
        return 1
    say(f"All checks passed. Data through {summary['last_date']}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
