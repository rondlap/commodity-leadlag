"""Command line: build the database and run the full scan.

    python -m leadlag.build            download real data, then scan
    python -m leadlag.build --demo     simulated data (offline), then scan
    python -m leadlag.build --scan     re-run the scan on the existing database
    python -m leadlag.build --model    only (re)fit the lead-lag model to every pair
"""
import argparse
import sys
import time

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--model", action="store_true")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--boot", type=int, default=200)
    a = ap.parse_args(argv)
    t0 = time.time()

    def say(msg):
        print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)

    from . import data as D
    from . import pipeline as P
    if a.model:
        P.run_model_scan(C.DB_PATH, progress=say, n_boot=a.boot, n_sims=min(a.sims, 40))
        return 0
    if not a.scan:
        if a.demo:
            from .demo import build_demo_database
            build_demo_database(C.DB_PATH, progress=say)
        else:
            status = D.build_database(C.DB_PATH, progress=say)
            bad = {k: v for k, v in status.items() if not v.startswith("ok")}
            if bad:
                say(f"WARNING: {len(bad)} series failed: {', '.join(bad)}")
    P.run_all(C.DB_PATH, progress=say, n_sims=a.sims)
    P.run_model_scan(C.DB_PATH, progress=say, n_boot=a.boot, n_sims=min(a.sims, 40))
    return 0


if __name__ == "__main__":
    sys.exit(main())
