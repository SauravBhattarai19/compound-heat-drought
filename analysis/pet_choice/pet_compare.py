"""I step 2: our FAO-56 PM ET0 (ERA5 inputs) vs ERA5's own potential evaporation (pev), CRU TS PET (FAO-56 PM
from station climatologies) and ERA5 actual evaporation (e), by UNEP aridity class.
Reports, area-weighted over each class: 1991-2020 mean annual total (mm/yr), share of cell-months with
negative values, Theil-Sen trend of the annual total 1950-2025 and 1979-2025 (mm/yr per decade, and
% of the 1991-2020 mean per decade), and the annual-series correlation with ET0.
Output: analysis_data/pet_choice/pet_by_class.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import drylands

C = ROOT / "analysis_data" / "cache"
OUT = ROOT / "analysis_data" / "pet_choice"; OUT.mkdir(exist_ok=True)
E = np.load(C / "era5_land.npz")
lat2 = np.repeat(E["lat"], E["lon"].size)[E["cell"]]
W = np.cos(np.deg2rad(lat2)); ai = E["ai"]
t = pd.DatetimeIndex(E["time"]); yrs = t.year.values; UY = np.unique(yrs)
src = {"ET0_FAO56_ERA5": E["PET"], "ERA5_pev": np.load(C / "era5_pev_land.npz")["X"],
       "CRU_PET_FAO56": np.load(C / "cru_pet_land.npz")["X"], "ERA5_e_actual": np.load(C / "era5_e_land.npz")["X"]}
groups = {lab: (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1]) for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
groups["drylands"] = ai < 0.65; groups["land"] = np.ones_like(ai, bool)
rows = []
ann_ref = {}
for g, m in groups.items():
    w = W * m
    for name, X in src.items():
        A = np.stack([X[yrs == y].sum(0) for y in UY])                     # (76, N) annual totals
        s = A @ w / w.sum()
        clim = s[(UY >= 1991) & (UY <= 2020)].mean()
        neg = float(((X < 0) * w).sum() / (w.sum() * X.shape[0]))
        k = UY >= 1979
        tr_full = pmk.sens_slope(s).slope * 10; tr79 = pmk.sens_slope(s[k]).slope * 10
        if name == "ET0_FAO56_ERA5":
            ann_ref[g] = s
        rows.append(dict(group=g, source=name, clim_1991_2020_mm_yr=clim, share_neg_months=neg,
                         trend_full_mm_dec=tr_full, trend_full_pct_dec=100 * tr_full / clim,
                         trend_1979_mm_dec=tr79, trend_1979_pct_dec=100 * tr79 / clim,
                         hr_p_1979=pmk.hamed_rao_modification_test(s[k]).p,
                         r_with_ET0=np.corrcoef(s, ann_ref[g])[0, 1]))
df = pd.DataFrame(rows)
df.to_csv(OUT / "pet_by_class.csv", index=False)
pd.set_option("display.width", 220, "display.float_format", "{:.3g}".format, "display.max_rows", 100)
print(df.to_string(index=False))
