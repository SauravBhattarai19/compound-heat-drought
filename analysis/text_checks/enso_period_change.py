"""Does ENSO contribute to the land-mean INCREASE? (2026-12-02; R1.6 consistency)

The submitted text tested this on the full-record Theil-Sen "average rate" (+0.187 -> +0.190 event-months/decade
after removing each ENSO phase's mean anomaly). The revision no longer reports full-record straight-line rates, so the
same test is expressed on the primary metric, the 1996-2025 minus 1950-1979 change, and on the OLS trend 1979-2025:
  anomalies = land-mean annual compound frequency minus its centred 21-year running mean (enso._running_mean_years,
  truncated at the record edges, as for the composites); phase = RONI DJF phase of each year (enso.annual_phase);
  adjusted series = series minus the mean anomaly of the year's phase; recompute the change and the trend.
Output: analysis_data/text_checks/enso_period_change.csv (+ stdout)
Run from the repo root: python3 analysis/text_checks/enso_period_change.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis/statistics"))
import robust_stats as RS
from chd import enso

DR = ROOT / "analysis_data"
S = pd.read_csv(DR / "swap/era5_1950_2025_series.csv", index_col=0)["land|compound|actual"]
yrs = S.index.values.astype(int); y = S.values.astype(float)
ph = enso.annual_phase().reindex(yrs)
assert ph.notna().all(), "phase missing"
anom = y - enso._running_mean_years(y)
means = pd.Series(anom).groupby(ph.values).mean()
adj = y - ph.map(means).values
rows = []
for lab, s in (("actual", y), ("ENSO phase means removed", adj)):
    pdif = RS.period_diff(s, yrs, (1950, 1979), (1996, 2025)); o = RS.ols_trend(s[yrs >= 1979])
    rows.append(dict(series=lab, change=pdif["diff"], change_lo=pdif["diff_lo"], change_hi=pdif["diff_hi"],
                     tr79=o["slope"] * 10, tr79_lo=o["lo"] * 10, tr79_hi=o["hi"] * 10))
df = pd.DataFrame(rows)
df.to_csv(DR / "text_checks/enso_period_change.csv", index=False)
print("phase counts:", ph.value_counts().to_dict())
print("phase mean anomalies:", means.round(3).to_dict())
print("mean year by phase:", pd.Series(yrs).groupby(ph.values).mean().round(1).to_dict())
print(df.round(3).to_string(index=False))
