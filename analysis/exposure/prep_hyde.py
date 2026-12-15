"""D step 1: HYDE 3.5 (baseline, gbc2025_7apr_base; annual 1950-2025, 5 arcmin) -> ERA5 land cells.

Conservative regridding: a 0.25-deg ERA5 cell spans 3x3 HYDE pixels, but ERA5 cell edges sit at
+-0.125 deg, i.e. 1.5 HYDE pixels off the HYDE tiling. Each HYDE pixel is therefore split into
2x2 sub-pixels (value/4, uniform within the pixel), padded by 3 sub-pixels and block-summed 6x6
-- the same pad/roll/block-sum used for LandScan in src/chd/population.py. Totals are preserved.
Output: analysis_data/cache/hyde35_land.npz with (76, N) float32 arrays on the era5_land cells:
pop, pop_urban, pop_rural (persons), cropland, irrigated, rainfed (km2), and `years`.
"""
from pathlib import Path
import time
import numpy as np
import xarray as xr
import cftime

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "analysis_data" / "hyde_3.5"
CACHE = ROOT / "analysis_data" / "cache"
E = np.load(CACHE / "era5_land.npz")
cell, elon = E["cell"], E["lon"]
YEARS = np.arange(1950, 2026)
SUB, BLOCK, SHIFT = 2, 6, 3
t0 = time.time()


def to_era5(a):
    """(2160, 4320) HYDE grid, rows 90N->90S, cols from -180 -> (721, 1440) ERA5 grid."""
    a = np.nan_to_num(a, nan=0.0).astype(np.float64)
    a = a[:, :4320] if a.shape[1] > 4320 else a
    s = np.repeat(np.repeat(a, SUB, 0), SUB, 1) / SUB ** 2          # (4320, 8640) 1/24 deg
    pad = np.zeros((s.shape[0] + 2 * SHIFT, s.shape[1]))
    pad[SHIFT:SHIFT + s.shape[0]] = s                               # rows start at 90.125N
    first = int(round((elon[0] - 0.125 + 180.0) * 24)) % s.shape[1]
    pad = np.roll(pad, -first, axis=1)
    out = pad.reshape(pad.shape[0] // BLOCK, BLOCK, pad.shape[1] // BLOCK, BLOCK).sum((1, 3))
    assert out.shape == (721, 1440), out.shape
    assert np.isclose(out.sum(), s.sum(), rtol=1e-9)
    return out


res = {}
for var, fname in [("pop", "population"), ("pop_urban", "urban_population"), ("pop_rural", "rural_population"),
                   ("cropland", "cropland"), ("irrigated", "total_irrigated"), ("rainfed", "total_rainfed")]:
    ds = xr.open_dataset(H / f"{fname}.nc", decode_times=False)
    v = list(ds.data_vars)[0]
    yrs = np.array([cftime.num2date(t, ds.time.attrs["units"], ds.time.attrs.get("calendar", "365_day")).year
                    for t in ds.time.values])
    assert np.all(np.diff(ds["lat"].values) < 0), "expected lat descending"
    out = np.empty((YEARS.size, cell.size), np.float32)
    glob = []
    for i, y in enumerate(YEARS):
        k = int(np.flatnonzero(yrs == y)[0])
        g = to_era5(ds[v].isel(time=k).values)
        out[i] = g.ravel()[cell]
        glob.append(g.sum())
    res[var] = out
    print(f"{var}: global {glob[0]:.4g} (1950) -> {glob[-1]:.4g} (2025); on analysis land "
          f"{out[-1].sum() / glob[-1]:.3f}  {time.time() - t0:.0f}s", flush=True)
np.savez(CACHE / "hyde35_land.npz", years=YEARS, **res)
print("saved hyde35_land.npz")
