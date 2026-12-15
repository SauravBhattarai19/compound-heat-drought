"""Empirical size (false-positive rate at alpha = 0.05) of the candidate trend tests under trend-free
AR(1) noise, for the series lengths used in the paper (n = 76, 47, 42). Chooses the test used for every
revised p-value (robust_stats.p_conservative). Output: analysis_data/audit/size_check.csv"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import robust_stats as RS

def one(args):
    phi, n, k = args
    rng = np.random.default_rng(10_000 * k + int(phi * 100) + n)
    e = np.zeros(n + 50); x = rng.normal(size=n + 50)
    for t in range(1, n + 50):
        e[t] = phi * e[t - 1] + x[t]
    y = np.round(e[50:], 2)
    p_bb, b = RS.mk_blockboot(y, B=400, seed=k)
    p_bb2, _ = RS.mk_blockboot(y, B=400, seed=k, block=min(n // 3, 2 * b))
    return dict(phi=phi, n=n, naive=RS.p_naive(y), hr_pmk=RS.p_hr(y, None, False), hr_all_floored=RS.p_hr(y, None, True),
                hr3_floored=RS.p_hr(y, 3, True), bb=p_bb, bb_2x=p_bb2, p_trend=RS.p_trend(y)[0])

if __name__ == "__main__":
    jobs = [(phi, n, k) for phi in (0.0, 0.3, 0.6, 0.8, 0.9) for n in (76, 47, 30) for k in range(400)]
    with Pool(96) as p:
        df = pd.DataFrame(p.map(one, jobs, chunksize=8))
    cols = ["naive", "hr_pmk", "hr_all_floored", "hr3_floored", "bb", "bb_2x", "p_trend"]
    size = df.groupby(["phi", "n"])[cols].agg(lambda s: np.nanmean(s < 0.05))
    out = Path(__file__).resolve().parents[2] / "analysis_data/audit/size_check.csv"
    size.to_csv(out)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(size.to_string())
