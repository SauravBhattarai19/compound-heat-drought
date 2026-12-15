"""Empirical size (false-positive rate at alpha = 0.05) of robust_stats.period_diff, the PRIMARY metric of the
revision (period change with an effective-n CI). size_check.py validated p_trend only; this checks the period test
under trend-free AR(1) noise for the three period designs used in the paper:
  full  1950-2025, 1950-1979 vs 1996-2025 (S1, the headline numbers)
  W1    1951-2020, 1951-1980 vs 1991-2020 (M / S2, cross-data-set table)
  W2    1983-2020, 1983-2001 vs 2002-2020 (M / S3, satellite era incl. CHIRPS, TAMSAT)
Two noise types: Gaussian AR(1), and zero-inflated counts (Poisson with an AR(1) log-intensity, mean about 1 per
year, like regional compound-month series).
Output: analysis_data/audit/size_check_period_diff.csv  (2026-11-16)"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import robust_stats as RS

DESIGNS = {"full": (np.arange(1950, 2026), (1950, 1979), (1996, 2025)),
           "W1": (np.arange(1951, 2021), (1951, 1980), (1991, 2020)),
           "W2": (np.arange(1983, 2021), (1983, 2001), (2002, 2020))}


def ar1(n, phi, rng, burn=100):
    x = rng.normal(size=n + burn); e = np.zeros(n + burn)
    for t in range(1, n + burn):
        e[t] = phi * e[t - 1] + x[t]
    return e[burn:] * np.sqrt(1 - phi ** 2)          # unit marginal variance


def one(args):
    design, noise, phi, k = args
    yrs, early, late = DESIGNS[design]
    rng = np.random.default_rng(1_000_003 * k + int(phi * 1000) + 7 * len(design) + (0 if noise == "gauss" else 13))
    e = ar1(yrs.size, phi, rng)
    y = e if noise == "gauss" else rng.poisson(np.exp(-0.3 + 0.6 * e)).astype(float)
    r = RS.period_diff(y, yrs, early, late)
    return dict(design=design, noise=noise, phi=phi, p=r["p_diff"])


if __name__ == "__main__":
    jobs = [(d, nz, phi, k) for d in DESIGNS for nz in ("gauss", "counts") for phi in (0.0, 0.3, 0.5, 0.7, 0.8)
            for k in range(2000)]
    with Pool(96) as p:
        df = pd.DataFrame(p.map(one, jobs, chunksize=50))
    size = df.groupby(["design", "noise", "phi"])["p"].agg(size_5pct=lambda s: np.nanmean(s < 0.05),
                                                           size_1pct=lambda s: np.nanmean(s < 0.01))
    out = Path(__file__).resolve().parents[2] / "analysis_data/audit/size_check_period_diff.csv"
    size.to_csv(out)
    pd.set_option("display.float_format", "{:.3f}".format)
    print(size.to_string())
