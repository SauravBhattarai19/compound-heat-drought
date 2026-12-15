"""D step 3 (extra check): exposure with ISIMIP3a histsoc population (HYDE-3.2-based, UN-scaled, annual
1901-2021, 15 arcmin) instead of HYDE 3.5, as a population-data sensitivity test (R3.1).

Regridding: ISIMIP cells are centred at x.125 (0.25-deg tiles offset by half a cell from ERA5); every
ERA5 cell overlaps four ISIMIP cells by one quarter each -> ERA5 count = 0.25 * sum of the 4 (conservative,
uniform within cells). 2022-2025 held at 2021 (ISIMIP ends 2021).
Same metrics as exposure.py: per-person frequency change and trend, total exposure and its decomposition,
Africa's share of the net rise, dryland share.
Output: analysis_data/exposure/isimip_vs_hyde.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import regions

C = ROOT / "analysis_data" / "cache"; SW = ROOT / "analysis_data" / "swap"
E = np.load(C / "era5_land.npz"); cell, ai, ar6 = E["cell"], E["ai"], E["ar6"]
ds = xr.open_dataset(ROOT / "analysis_data/isimip3a_histsoc/population_histsoc_15arcmin_annual_1901_2021.nc", decode_times=False)
assert np.isclose(ds.lat.values[0], 89.875) and np.isclose(ds.lon.values[0], -179.875)
years_is = 1850 + ds.time.values.astype(int)          # 'years since 1850'
assert years_is[0] == 1901 and years_is[-1] == 2021
YEARS = np.arange(1950, 2026)
iso = np.empty((YEARS.size, cell.size), np.float32)
for i, y in enumerate(YEARS):
    k = int(np.flatnonzero(years_is == min(y, 2021))[0])
    a = np.nan_to_num(ds["total-population"].isel(time=k).values.astype(np.float64))     # (720,1440) N->S
    # ERA5 row j (lat 90-0.25j) sits between ISIMIP rows j-1 and j; col c (lon -180+0.25c) between cols c-1 and c
    pad = np.zeros((722, 1440)); pad[1:721] = a
    e5 = 0.25 * (pad[0:721] + pad[1:722] + np.roll(pad[0:721], 1, axis=1) + np.roll(pad[1:722], 1, axis=1))
    assert np.isclose(e5.sum(), a.sum())
    iso[i] = e5.ravel()[cell]
HY = np.load(C / "hyde35_land.npz")
print(f"world pop on analysis land 2020: ISIMIP {iso[70].sum() / 1e9:.2f} bn, HYDE {HY['pop'][70].sum() / 1e9:.2f} bn; "
      f"1950: {iso[0].sum() / 1e9:.2f} vs {HY['pop'][0].sum() / 1e9:.2f}")
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev))
afr = np.isin(ar6, [i for i, a in AB.items() if a in ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]])
dry = ai < 0.65
rows = []
for exp, y0, y1, nper in [("era5_1950_2025", 1950, 2025, 30), ("cruP_era5PET_1950_2025", 1950, 2025, 30),
                          ("gpccP_era5PET_1950_2020", 1950, 2020, 30), ("chirpsP_era5PET_1981_2025", 1981, 2025, 15),
                          ("era5_1981_2025_chirpsmask", 1981, 2025, 15)]:
    d = np.load(SW / f"{exp}_cells.npz"); h = d["compound"].astype(np.float32); yy = d["years"]
    kk = (yy >= y0) & (yy <= y1); h, yy = h[kk], yy[kk]
    ok = d["use"]; h = np.where(ok, h, 0)
    for pname, P0 in (("HYDE3.5", HY["pop"]), ("ISIMIP3a", iso)):
        P = P0[np.searchsorted(YEARS, yy)] * ok
        f = (P * h).sum(1) / P.sum(1)
        e, l = slice(0, nper), slice(len(yy) - nper, len(yy))
        H0, H1, Q0, Q1 = h[e].mean(0), h[l].mean(0), P[e].mean(0), P[l].mean(0)
        dE = (Q1 * H1).sum() - (Q0 * H0).sum(); dEc = Q1 * H1 - Q0 * H0
        k79 = yy >= 1979
        rows.append(dict(exp=exp, pop=pname, f_pct=100 * (f[l].mean() / f[e].mean() - 1), f_ts79=pmk.sens_slope(f[k79]).slope * 10,
                         E_early_bn=(Q0 * H0).sum() / 1e9, E_late_bn=(Q1 * H1).sum() / 1e9,
                         share_hazard=(Q0 * (H1 - H0)).sum() / dE, share_pop=(H0 * (Q1 - Q0)).sum() / dE,
                         africa_pop_share=Q1[afr].sum() / Q1.sum(), africa_dE_share=dEc[afr].sum() / dE,
                         dry_pop_share=Q1[dry].sum() / Q1.sum(), dry_dE_share=dEc[dry].sum() / dE))
df = pd.DataFrame(rows)
df.to_csv(ROOT / "analysis_data/exposure/isimip_vs_hyde.csv", index=False)
pd.set_option("display.width", 220, "display.float_format", "{:.3g}".format)
print(df.to_string(index=False))
