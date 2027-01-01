"""Shared paths and functions for the 24-hour rerun (analysis U, 2026-12-31).

Question: do the paper's results hold when every daily value comes from all 24 hourly ERA5 values instead of
00/06/12/18 UTC, and when PET is computed with a monthly step (decision of 2026-12-29)?
The definition is the submitted one; only the inputs change. All arrays are on the paper's analysis-land cells
(analysis_data/cache/era5_land.npz, `cell`), months 1950-01..2025-12.
"""
import calendar
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import config as C
from chd import pet, thresholds, heatwave

DR = ROOT / "analysis_data"; OUT = DR / "h24"
LAND = OUT / "land_daily"            # one .npy per variable and month (days, cells); derived, deletable
YM = [(y, m) for y in range(1950, 2026) for m in range(1, 13)]
VARS = {"temp": ("tasmax", "tasmin"), "pr": ("pr",), "rad": ("rs", "rl"), "ea": ("ea",), "wind": ("u2",), "ps": ("ps",)}


def land_file(v, y, m):
    return LAND / v / f"{y}_{m:02d}.npy"


def heat_months(tx, times):
    """Submitted heat definition on (days, cells) Tmax: 1961-1990 T90 (day of year +/-15 d), runs >= 3 days."""
    import pandas as pd
    t = pd.DatetimeIndex(times); doy = t.dayofyear.values.astype(np.int64)
    b = np.flatnonzero((t.year >= 1961) & (t.year <= 1990))
    widx, cnt = thresholds._window_indices(doy[b], C.HW_WINDOW_DAYS)
    t90 = thresholds._percentile_kernel(tx[b[0]:b[-1] + 1], widx, cnt, float(C.HW_PERCENTILE))
    d2m = ((t.year.values - 1950) * 12 + t.month.values - 1).astype(np.int64)
    days, _ = heatwave._monthly_hw_kernel(tx, t90, doy, C.HW_MIN_DURATION, d2m, 912)
    return days, t90


def et0(tasmax, tasmin, rs, rl, u2, ea, ps, G=0.0):
    """pet.et0_fao56 with a soil heat flux term G (MJ m-2 day-1); identical to it for G = 0."""
    tm = (tasmax + tasmin) / 2.0
    dl, gm = pet.svp_slope(tm), pet.CP_RATIO * ps
    vpd = np.maximum((pet.svp(tasmax) + pet.svp(tasmin)) / 2.0 - ea, 0.0)
    lw = C.EMISSIVITY * C.STEFAN_BOLTZ * ((tasmax + 273.15) ** 4 + (tasmin + 273.15) ** 4) / 2.0
    rn = (1.0 - C.ALBEDO) * rs - (lw - rl)
    return np.maximum((0.408 * dl * (rn - G) + gm * (900.0 / (tm + 273.15)) * u2 * vpd) / (dl + gm * (1.0 + 0.34 * u2)), 0.0)
