#!/usr/bin/env python3
"""L2 (24-hour version): one pass over the 24-hour daily fields, global grid.
  .tasmax_cache/1950_2025/{tx,doy,times_ns}.npy   daily Tmax (same layout as thresholds.load_tasmax_sequential_cached)
  .monthly_means/<var>.npy (912, 721, 1440)       monthly means of the FAO-56 inputs and monthly P totals
  L2_monthly.zarr (pet, P, D)                     PET with the monthly FAO-56 step and soil heat flux (pet.monthly_et0)
usage: 02_pet_waterbalance.py [--workers 6]"""
import argparse, calendar, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R)]
import config as C
from chd import io, pet
YM = [(y, m) for y in range(C.YEAR_START, C.YEAR_END + 1) for m in range(1, 13)]
ND = np.array([calendar.monthrange(*q)[1] for q in YM]); OFF = np.r_[0, ND.cumsum()]
V = ("tasmax", "tasmin", "rs", "rl", "u2", "ea", "ps"); G = (721, 1440)
TXD = C.TASMAX_CACHE_DIR / "1950_2025"; MM = R / ".monthly_means"


def month(i):
    z = xr.open_zarr(C.daily_month_zarr(*YM[i]), chunks=None)
    for v in V + ("pr",):
        a = z[v].values; assert a.shape == (ND[i],) + G and np.isfinite(a).all(), (YM[i], v)
        if v == "tasmax": np.load(TXD / "tx.part.npy", mmap_mode="r+")[OFF[i]:OFF[i + 1]] = a
        np.load(MM / f"{v}.npy", mmap_mode="r+")[i] = a.sum(0, dtype=np.float64) if v == "pr" else a.mean(0, dtype=np.float64)
    return i


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6); a = ap.parse_args(); t0 = time.time()
    done = MM / "done.npy"; TXD.mkdir(parents=True, exist_ok=True); MM.mkdir(exist_ok=True)
    if not done.exists():
        np.lib.format.open_memmap(TXD / "tx.part.npy", "w+", np.float32, (int(OFF[-1]),) + G)
        for v in V + ("pr",): np.lib.format.open_memmap(MM / f"{v}.npy", "w+", np.float32, (912,) + G)
        np.save(done, np.zeros(912, bool))
    ok = np.load(done); todo = np.flatnonzero(~ok)
    with ProcessPoolExecutor(a.workers) as ex:
        for k, f in enumerate(as_completed([ex.submit(month, int(i)) for i in todo]), 1):
            ok[f.result()] = True
            if k % 24 == 0 or k == todo.size:
                np.save(done, ok); r = (time.time() - t0) / k; print(f"{k}/{todo.size}  {r:.2f} s/month  left {r * (todo.size - k) / 60:.0f} min", flush=True)
    assert ok.all()
    t = np.datetime64("1950-01-01") + np.arange(OFF[-1])
    np.save(TXD / "doy.npy", pd.DatetimeIndex(t).dayofyear.values.astype(np.int64)); np.save(TXD / "times_ns.npy", t.astype("datetime64[ns]").astype("int64"))
    if (TXD / "tx.part.npy").exists(): (TXD / "tx.part.npy").rename(TXD / "tx.npy")
    M = {v: np.load(MM / f"{v}.npy") for v in V}; P = np.load(MM / "pr.npy"); E = np.empty_like(P)
    gs = pet.soil_heat_flux((M["tasmax"] + M["tasmin"]) / 2.0)
    for i in range(912): E[i] = pet.et0_fao56(*(M[v][i] for v in ("tasmax", "tasmin", "rs", "rl", "u2", "ea", "ps")), gs[i]) * ND[i]
    ref = xr.open_zarr(C.daily_month_zarr(1950, 1)); d = ("time", "latitude", "longitude")
    out = xr.Dataset({"pet": (d, E), "P": (d, P), "D": (d, P - E)},
                     coords={"time": np.array([np.datetime64(f"{y}-{m:02d}-01", "ns") for y, m in YM]), "latitude": ref["latitude"], "longitude": ref["longitude"]},
                     attrs=dict(title="Monthly water balance (L2), 24-hour inputs, monthly FAO-56 step with soil heat flux"))
    for v, n in (("pet", "reference ET (FAO-56 PM, monthly step)"), ("P", "total precipitation"), ("D", "climatic water balance P-PET")): out[v].attrs.update(units="mm/month", long_name=n)
    io.write_zarr(out.chunk({"time": -1, "latitude": C.TILE_LAT, "longitude": C.TILE_LON}), C.MONTHLY_ZARR); print(f"L2 written {time.time() - t0:.0f}s", flush=True)
