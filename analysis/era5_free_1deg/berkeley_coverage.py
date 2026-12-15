"""Berkeley Earth daily TMAX coverage checks behind the design choices of analysis H (cited in FINDINGS.md).

1. Leap-day convention and record end (file 1950s and 2020s).
2. Fraction of valid days per cell by decade, by AR6 region (non-Antarctic land, land_mask > 0.5).
3. Year-by-year land missingness 1950-1969 and 2020-2024 (-> window starts 1951; ends 2023).
4. Share of non-Antarctic 1-deg land kept by build_heat.py and the least-covered AR6 regions.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import regions

B = ROOT / "analysis_data/berkeley_tmax"
fin = {}
for dec in range(1950, 2030, 10):
    ds = xr.open_dataset(B / f"Complete_TMAX_Daily_LatLong1_{dec}.nc")
    lat, lon = ds.latitude.values, ds.longitude.values
    land = (ds.land_mask.values > 0.5) & (lat[:, None] > -60)
    a = ds.temperature.values
    fin[dec] = np.isfinite(a).mean(0)
    y, m, d, doy = [ds[v].values.astype(int) for v in ("year", "month", "day", "day_of_year")]
    if dec in (1950, 2020):
        k = np.where((m == 2) & (d == 29))[0]
        print(f"{dec}s: first {y[0]}-{m[0]}-{d[0]} last {y[-1]}-{m[-1]}-{d[-1]}; Feb29 doy {doy[k][:2]}, next-day doy {doy[k + 1][:2]}, max doy {doy.max()}")
    if dec in (1950, 1960, 2020):
        nanf = np.isnan(a[:, land]).mean(1)
        for yy in np.unique(y):
            print(f"  {yy}: land NaN {nanf[y == yy].mean():.3f}")
w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, lon.size))
like = xr.DataArray(np.zeros((lat.size, lon.size)), coords={"latitude": lat, "longitude": lon}, dims=("latitude", "longitude"))
r = regions.ar6_land_regions(like).values
tab = regions.ar6_region_table()
out = {"land": [(f[land] * w[land]).sum() / w[land].sum() for f in fin.values()]}
for _, t in tab.iterrows():
    msk = land & (r == t.region_index)
    if msk.sum() > 20:
        out[t.abbrev] = [(f[msk] * w[msk]).sum() / w[msk].sum() for f in fin.values()]
print(pd.DataFrame(out, index=[f"{d}s" for d in fin]).T.round(2).to_string())
H = np.load(ROOT / "analysis_data/obs1deg/heat.npz")
kept = np.zeros(lat.size * lon.size, bool); kept[H["cells"]] = True; kept = kept.reshape(lat.size, lon.size)
print(f"kept area share of non-Antarctic 1-deg land: {(w * kept).sum() / (w * land).sum():.3f} ({kept.sum()} of {land.sum()} cells)")
cov = []
for _, t in tab.iterrows():
    msk = land & (r == t.region_index)
    if msk.sum() > 20:
        cov.append((t.abbrev, round(float((w * (kept & msk)).sum() / (w * msk).sum()), 2)))
print("least covered:", sorted(cov, key=lambda x: x[1])[:12])
