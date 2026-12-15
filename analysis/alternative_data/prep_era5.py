"""Step 1: cache the ERA5 inputs of the submitted definition on analysis-land cells (NVMe).

Analysis land = the paper's mask (Natural Earth land minus Antarctica, manuscript_figures._analysis_land).
Saves analysis_data/cache/era5_land.npz with, per land cell n (flattened lat-lon index `cell`):
  P, PET (mm/month, 1950-2025, float32, shape (912, N)), heat (bool, (912, N): >=1 HW day in the
  month, 1961-1990 T90 baseline, from L5), plus lat/lon/AI/AR6-region per cell and the grid.
"""
import sys
import time
from pathlib import Path
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import config as C
from chd import manuscript_figures as mf, regions

OUT = ROOT / "analysis_data" / "cache"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()
ctx = mf._Ctx()
land = ctx.land.values
cell = np.flatnonzero(land.ravel())
print("land cells", cell.size, flush=True)
reg = regions.ar6_land_regions(ctx.land).values.ravel()[cell]


def take(da):
    """(T, lat, lon) zarr variable -> (T, N) float32 on land cells, read in time blocks."""
    T = da.shape[0]
    out = np.empty((T, cell.size), np.float32)
    for i in range(0, T, 96):
        out[i:i + 96] = da[i:i + 96].values.reshape(min(96, T - i), -1)[:, cell]
        print(f"  {da.name} {i + 96}/{T}  {time.time() - t0:.0f}s", flush=True)
    return out


mon = xr.open_zarr(C.MONTHLY_ZARR)
P = take(mon["P"]); PET = take(mon["pet"])
heat = take(xr.open_zarr(C.compound_zarr(C.HW_BASELINES[mf.HW], mf.TS, C.SPEI_CALIB_PERIODS[mf.CALIB]))["heat"]).astype(bool)
np.savez(OUT / "era5_land.npz", P=P, PET=PET, heat=heat, cell=cell,
         lat=ctx.lat, lon=ctx.lon, ai=ctx.ai.ravel()[cell], ar6=reg,
         time=mon["time"].values)
print("saved", OUT / "era5_land.npz", f"{time.time() - t0:.0f}s", flush=True)
