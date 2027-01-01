#!/usr/bin/env python3
"""Build the 24-hour daily fields (src/chd/daily24.py), one variable group after another.
Resumable: finished months are skipped.
    python scripts/01_build_daily.py --workers 12 [--groups temp pr] [--years 1950 2025]"""
import argparse, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "src"), str(R)]
from chd import daily24 as D


def one(job):
    try:
        D.build(*job); return job, None
    except Exception as e:
        return job, repr(e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--groups", nargs="+", default=list(D.GROUPS))
    ap.add_argument("--years", nargs=2, type=int, default=[1950, 2025])
    a = ap.parse_args(); failed = 0
    for g in a.groups:
        jobs = [(g, y, m) for y in range(a.years[0], a.years[1] + 1) for m in range(1, 13)]
        jobs = [j for j in jobs if not D.io.already_done(D.store(*j))]
        print(f"GROUP {g}: {len(jobs)} months to build", flush=True); t0 = time.time()
        with ProcessPoolExecutor(a.workers) as ex:
            for i, f in enumerate(as_completed([ex.submit(one, j) for j in jobs]), 1):
                job, err = f.result()
                if err:
                    failed += 1; print("FAIL", job, err, flush=True)
                if i % 12 == 0 or i == len(jobs):
                    r = (time.time() - t0) / i
                    print(f"  {g} {i}/{len(jobs)}  {r:.1f} s/month  left {r * (len(jobs) - i) / 3600:.2f} h", flush=True)
        print(f"GROUP DONE {g}", flush=True)
    print("ALL DONE failed", failed, flush=True)
