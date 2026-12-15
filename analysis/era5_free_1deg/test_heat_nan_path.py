"""TEST 3 (AUDIT_REPORT B11): the NaN path of common.heat_months, used by the station (C), Berkeley (H)
and CPC (J) analyses, against an independent pure-Python reference implementation.

Reference rules (as documented in common.py): T90 per day-of-year from the non-missing 1961-1990 values in
the +-15-day window, linear interpolation between order statistics, undefined (no hot days) if fewer than
90% of the window sample is present; hot day = Tmax > T90; a missing day is not hot and breaks a run;
heatwave = run of >= 3 hot days; heatwave month = >= 1 heatwave day.
Data: ERA5 1-deg Tmax of analysis H at 30 random cells, with (a) 5% of days removed at random and
(b) whole 20-day gaps removed, plus (c) one cell with a 15% gap rate in the baseline (T90 undefined on
some days). Pass = zero mismatching cell-months.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from common import heat_months

OB = ROOT / "analysis_data/obs1deg"
bt = pd.DatetimeIndex(np.load(OB / "times.npy").astype("datetime64[us]"))
k = bt.year <= 2000
times = bt[k]
rng = np.random.default_rng(42)
tx_all = np.load(OB / "tx_e5.npy", mmap_mode="r")
cols = rng.choice(tx_all.shape[1], 30, replace=False)
tx = np.asarray(tx_all[k][:, cols], np.float32).copy()
tx[rng.random(tx.shape) < 0.05] = np.nan
for c in range(10):
    s = rng.integers(0, tx.shape[0] - 20); tx[s:s + 20, c] = np.nan
base = (times.year >= 1961) & (times.year <= 1990)
tx[np.flatnonzero(base)[rng.random(base.sum()) < 0.15], 29] = np.nan


def reference(x, times):
    doy = times.dayofyear.values; yrs = times.year.values
    bidx = np.flatnonzero((yrs >= 1961) & (yrs <= 1990))
    t90 = np.full(367, np.nan)
    for d in range(1, 367):
        offs = {((d - 1 + o) % 366) + 1 for o in range(-15, 16)}
        sel = bidx[np.isin(doy[bidx], list(offs))]
        v = x[sel]; n0 = v.size; v = np.sort(v[np.isfinite(v)])
        if v.size < 0.9 * n0:
            continue
        r = 0.9 * (v.size - 1); lo = int(r); f = r - lo
        t90[d] = v[lo] * (1 - f) + v[lo + 1] * f if lo + 1 < v.size else v[lo]
    hot = np.array([np.isfinite(x[i]) and np.isfinite(t90[doy[i]]) and x[i] > t90[doy[i]] for i in range(x.size)])
    hwday = np.zeros(x.size, bool); i = 0
    while i < x.size:
        if hot[i]:
            j = i
            while j < x.size and hot[j]:
                j += 1
            if j - i >= 3:
                hwday[i:j] = True
            i = j
        else:
            i += 1
    ym = yrs * 12 + times.month.values - 1
    return np.array([hwday[ym == u].any() for u in np.unique(ym)])


hw, months, _ = heat_months(np.ascontiguousarray(tx), times.values)
mism = sum(int((hw[:, c] != reference(tx[:, c].astype(np.float64), times)).sum()) for c in range(tx.shape[1]))
print(f"TEST 3 NaN path: {hw.size} cell-months, mismatches {mism} -> {'PASS' if mism == 0 else 'FAIL'}")
