"""L: Hamed-Rao diagnostics for the headline series (AUDIT_REPORT B1, section 2 table).

For each series: naive MK p, pymannkendall Hamed-Rao (all lags) factor and p, the floored lag-3 variant,
the block-bootstrap MK p, and the primary AR(1)-model p_trend of robust_stats. Shows where pymannkendall's
n/n* falls below 1 (anti-conservative) or below 0 (NaN).
Output: analysis_data/audit/hr_diagnostics.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import robust_stats as RS

S = {}
cs = pd.read_csv(ROOT / "figures/manuscript/nature/cache/series.csv", index_col=0)
for c in ["land|compound", "land|heat", "land|drought", "hyper-arid|compound", "humid|compound", "drylands|compound"]:
    S[f"ERA5 {c}"] = cs[c]
for lab, ex in [("CRU-full", "cruP_cruPET_1950_2025"), ("CRU-P", "cruP_era5PET_1950_2025"), ("GPCC-P", "gpccP_era5PET_1950_2020")]:
    d = pd.read_csv(ROOT / f"analysis_data/swap/{ex}_series.csv", index_col=0)
    for v in ("compound", "drought"):
        S[f"{lab} land|{v}"] = d[f"land|{v}|actual"]
ls = pd.read_csv(ROOT / "analysis_data/obs1deg/land_series.csv", index_col=0)
for c in ["bexcru|compound", "e5xcru|drought", "e5xe5|drought", "bexgpcc_cruPET|compound", "be|heat"]:
    S[f"1deg {c}"] = ls[c].dropna()
rows = []
for name, s in S.items():
    for win, k in (("full", np.ones(len(s), bool)), ("1979-end", s.index.values >= 1979)):
        y = s.values[k].astype(float)
        r = RS.trend_tests(y, B=2000)
        rows.append(dict(series=name, window=win, n=r["n"], ts_per_dec=r["ts"] * 10, rho1=r["rho1"], phi_bc=r["phi_bc"],
                         p_naive=r["p_naive"], hr_factor_pmk=r["hr_factor_pmk_all_lags"], p_hr_pmk=r["p_hr_pmk_all_lags"],
                         p_hr3_floored=r["p_hr"], p_blockboot=r["p_bb"], hr_factor_ar1=r["hr_factor_ar1"], p_trend=r["p_trend"]))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "analysis_data/audit/hr_diagnostics.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
print(df.to_string(index=False))
