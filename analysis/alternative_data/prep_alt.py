"""Step 2: regrid an alternative monthly data set onto the ERA5 analysis-land cells.

usage: python prep_alt.py cru_pre | cru_pet | gpcc | chirps

Method (same for all): block-mean to <=0.25 deg if finer (CHIRPS 0.05 -> 0.25, 5x5 mean),
bilinear interpolation to the ERA5 0.25-deg cell centres, and nearest valid source cell where
bilinear is undefined (coast, dateline). Units -> mm/month. Output analysis_data/cache/<name>_land.npz
with X (T, N) float32 on the same land cells as era5_land.npz, the time axis, and for CRU/GPCC the
per-cell share of months with >=1 contributing station/gauge (`support`).
"""
import gzip
import shutil
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
DR = ROOT / "analysis_data"
CACHE = DR / "cache"
E = np.load(CACHE / "era5_land.npz")
cell, elat, elon = E["cell"], E["lat"], E["lon"]
LAT2, LON2 = np.meshgrid(elat, elon, indexing="ij")
clat, clon = LAT2.ravel()[cell], LON2.ravel()[cell]
t0 = time.time()


def gunzip(p):
    out = p.with_suffix("")
    if not out.exists():
        with gzip.open(p, "rb") as fi, open(out, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 24)
    return out


def regrid(da, latn, lonn, block=24):
    """(time, lat, lon) on a regular grid -> (T, N) on ERA5 land cells."""
    da = da.sortby(latn).sortby(lonn)
    slat, slon = da[latn].values, da[lonn].values
    # nearest-valid fallback map built from the time-mean field
    mean = da.isel(time=slice(0, min(120, da.sizes["time"]))).mean("time").values
    sv = np.isfinite(mean)
    SL, SO = np.meshgrid(slat, slon, indexing="ij")
    tree = cKDTree(np.column_stack([SL[sv], SO[sv]]))
    _, nn = tree.query(np.column_stack([clat, clon]))
    nn_flat = np.flatnonzero(sv.ravel())[nn]
    T = da.sizes["time"]
    out = np.empty((T, cell.size), np.float32)
    tlat = xr.DataArray(clat, dims="n"); tlon = xr.DataArray(clon, dims="n")
    for i in range(0, T, block):
        blk = da.isel(time=slice(i, i + block)).load()
        lin = blk.interp({latn: tlat, lonn: tlon}, method="linear").values
        near = blk.values.reshape(blk.shape[0], -1)[:, nn_flat]
        out[i:i + block] = np.where(np.isfinite(lin), lin, near)
        print(f"  {i + block}/{T}  {time.time() - t0:.0f}s", flush=True)
    return out


def save(name, X, times, support=None):
    kw = dict(X=X, time=np.asarray(times, "datetime64[ns]"))
    if support is not None:
        kw["support"] = support
    np.savez(CACHE / f"{name}_land.npz", **kw)
    print("saved", name, X.shape, f"{time.time() - t0:.0f}s", flush=True)


def month_start(t):
    return pd.to_datetime(pd.DatetimeIndex(t).strftime("%Y-%m-01"))


which = sys.argv[1]
if which in ("cru_pre", "cru_pet"):
    v = which.split("_")[1]
    ds = xr.open_dataset(gunzip(DR / f"cru_ts4.10/cru_ts4.10.1901.2025.{v}.dat.nc.gz"))
    ds = ds.sel(time=slice("1950-01-01", "2025-12-31"))
    da = ds[v]
    if v == "pet":  # CRU TS PET is mm/day
        da = da * da["time"].dt.days_in_month
    X = regrid(da, "lat", "lon")
    sup = None
    if "stn" in ds:
        st = (ds["stn"] > 0).mean("time")
        sup = regrid(st.expand_dims(time=[ds.time.values[0]]), "lat", "lon")[0]
    save(which, X, month_start(ds.time.values), sup)
elif which == "gpcc":
    files = sorted((DR / "gpcc_v2022").glob("full_data_monthly_v2022_*_025.nc.gz"))
    ds = xr.open_mfdataset([gunzip(f) for f in files], combine="by_coords")
    ds = ds.sel(time=slice("1950-01-01", "2020-12-31"))
    X = regrid(ds["precip"], "lat", "lon")
    sup = regrid((ds["numgauge"] > 0).mean("time").expand_dims(time=[ds.time.values[0]]),
                 "lat", "lon")[0]
    save("gpcc", X, month_start(ds.time.values), sup)
elif which == "tamsat":
    # TAMSAT v3.1 monthly (Africa only, 0.0375 deg, 1983-): the unfilled `rfe` field, except where it is
    # missing -- 8 whole months without satellite data (1983-01, 1985-02, 1988-11/12, 1989-01/09, 1992-02,
    # 1996-10) plus scattered cells, 1.6% of cell-months -- where TAMSAT's climatology-infilled `rfe_filled`
    # is used (conservative: climatological infill can only damp trends). Coarsen 6x6 (0.225 deg) then
    # bilinear to ERA5 cells; cells outside the TAMSAT domain stay NaN (no nearest fill).
    files = sorted((DR / "tamsat_v3.1").glob("rfe*_*.v3.1.nc"))
    ds = xr.open_mfdataset(files, combine="by_coords")
    da = ds["rfe"].fillna(ds["rfe_filled"]).sel(time=slice("1983-01-01", "2025-12-31"))
    da = da.where(da >= 0).coarsen(lat=6, lon=6, boundary="trim").mean()
    da = da.sortby("lat").sortby("lon")
    tlat = xr.DataArray(clat, dims="n"); tlon = xr.DataArray(clon, dims="n")
    X = np.empty((da.sizes["time"], cell.size), np.float32)
    for i in range(0, da.sizes["time"], 24):
        X[i:i + 24] = da.isel(time=slice(i, i + 24)).load().interp(lat=tlat, lon=tlon, method="linear").values
        print(f"  {i + 24}/{da.sizes['time']}  {time.time() - t0:.0f}s", flush=True)
    save("tamsat", X, month_start(da.time.values))
elif which == "chirps":
    ds = xr.open_dataset(DR / "chirps_v3/chirps-v3.0.monthly.nc", chunks={"time": 12})
    latn = "latitude" if "latitude" in ds.dims else "lat"
    lonn = "longitude" if "longitude" in ds.dims else "lon"
    da = ds["precip"].sel(time=slice("1981-01-01", "2025-12-31"))
    da = da.where(da >= 0)
    da = da.coarsen({latn: 5, lonn: 5}, boundary="trim").mean()
    X = regrid(da, latn, lonn, block=12)
    # CHIRPS covers 60S-60N only: outside, mark as missing rather than nearest-filled
    X[:, (clat > 60) | (clat < -60)] = np.nan
    save("chirps", X, month_start(da.time.values))
