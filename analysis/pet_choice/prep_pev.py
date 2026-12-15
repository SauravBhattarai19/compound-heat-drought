"""I step 1: ERA5 monthly-mean potential evaporation (pev) and evaporation (e) -> ERA5 land cells, mm/month.

ERA5 monthly means of accumulated fields are mean daily accumulations (m of water per day); the ECMWF
sign convention is downward-positive, so evaporation is negative. mm/month = -value * 1000 * days.
Writes cache/era5_pev_land.npz and cache/era5_e_land.npz in the run_swap.py format (X, time).
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "analysis_data" / "cache"
E = np.load(CACHE / "era5_land.npz")
ds = xr.open_dataset(ROOT / "analysis_data/era5_pev/era5_monthly_pev_e_1950_2025.nc")
ds = ds.assign_coords(longitude=(((ds.longitude + 180) % 360) - 180)).sortby("longitude")
assert np.allclose(ds.longitude.values, E["lon"]) and np.allclose(ds.latitude.values, E["lat"])
t = pd.to_datetime(pd.DatetimeIndex(ds.valid_time.values).strftime("%Y-%m-01"))
assert (t == pd.DatetimeIndex(E["time"])).all()
dim = t.days_in_month.values[:, None].astype(np.float32)
for v in ("pev", "e"):
    X = np.empty((len(t), E["cell"].size), np.float32)
    for i in range(0, len(t), 120):
        X[i:i + 120] = ds[v].isel(valid_time=slice(i, i + 120)).values.reshape(-1, 721 * 1440)[:, E["cell"]]
    X = -X * 1000.0 * dim
    np.savez(CACHE / f"era5_{v}_land.npz", X=X, time=t.values)
    print(v, "mm/month: land mean", float(np.nanmean(X)), "min", float(np.nanmin(X)), "share<0", float((X < 0).mean()))
