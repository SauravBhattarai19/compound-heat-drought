"""H step 1: daily Tmax on the Berkeley 1-deg land cells, 1951-2023, for Berkeley Earth and ERA5,
then heatwave months (1961-1990 T90; pipeline definition) for both.

Berkeley absolute Tmax = climatology[Berkeley day_of_year] + anomaly (Berkeley's own convention).
ERA5 = the pipeline's daily Tmax from all 24 hourly values (.tasmax_cache), area-weighted onto the 1-deg
cells over Natural Earth land 0.25-deg cells only (cells with < 50% land coverage dropped).
Berkeley's missing days are imposed on ERA5 too, so missingness cannot create a difference.
1-deg cells kept: Berkeley land_mask > 0.5, lat > -60, ERA5 land coverage >= 0.5, and Berkeley
finite on >= 99% of days 1951-2023 and >= 99% of days 1961-1990.
Output: analysis_data/obs1deg/heat.npz
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from chd import viz
from common import heat_months, stencil_rows_cols, to_1deg

OUT = ROOT / "analysis_data" / "obs1deg"; OUT.mkdir(exist_ok=True)
Y0, Y1 = 1951, 2023
t0 = time.time()

# ---- Berkeley ------------------------------------------------------------------------------
parts, tparts = [], []
for dec in range(1950, 2030, 10):
    ds = xr.open_dataset(ROOT / f"analysis_data/berkeley_tmax/Complete_TMAX_Daily_LatLong1_{dec}.nc")
    y = ds.year.values.astype(int)
    k = (y >= Y0) & (y <= Y1)
    if not k.any():
        continue
    if dec == 1950:
        lat1, lon1 = ds.latitude.values, ds.longitude.values      # lat ascending
        bmask = ds.land_mask.values > 0.5
    doyb = ds.day_of_year.values.astype(int)[k]
    clim = ds.climatology.values                                      # (365, lat, lon)
    anom = ds.temperature.values[k]
    parts.append((clim[np.clip(doyb, 1, 365) - 1] + anom).astype(np.float32))
    tparts.append(pd.to_datetime(dict(year=y[k], month=ds.month.values.astype(int)[k],
                                      day=ds.day.values.astype(int)[k])).values)
    print("BE", dec, f"{time.time() - t0:.0f}s", flush=True)
be = np.concatenate(parts); times = np.concatenate(tparts); del parts
assert pd.DatetimeIndex(times).is_monotonic_increasing and len(times) == (pd.Timestamp(f"{Y1}-12-31") - pd.Timestamp(f"{Y0}-01-01")).days + 1

# ---- ERA5 -> 1 deg ---------------------------------------------------------------------------
cache = ROOT / ".tasmax_cache" / "1950_2025"
tx = np.load(cache / "tx.npy", mmap_mode="r")
et = pd.DatetimeIndex(np.load(cache / "times_ns.npy").astype("datetime64[ns]"))
ke = np.flatnonzero((et.year >= Y0) & (et.year <= Y1))
assert (et[ke].values == times).all()
lat25 = np.linspace(90, -90, 721); lon25 = -180 + 0.25 * np.arange(1440)
like = xr.DataArray(np.zeros((721, 1440)), coords={"latitude": lat25, "longitude": lon25}, dims=("latitude", "longitude"))
land25 = viz.land_mask(like).values
R, Cc = stencil_rows_cols(lat1, lon1, lat25, lon25)
_, cov = to_1deg(np.ones((721, 1440)), R, Cc, lat25, mask25=land25)
fin_be = np.isfinite(be)
yrs = pd.DatetimeIndex(times).year
keep = (bmask & (lat1[:, None] > -60) & (cov >= 0.5)
        & (fin_be.mean(0) >= 0.99) & (fin_be[(yrs >= 1961) & (yrs <= 1990)].mean(0) >= 0.99))
cells = np.flatnonzero(keep.ravel())
print("1-deg cells kept:", cells.size, f"{time.time() - t0:.0f}s", flush=True)
e5 = np.empty((len(ke), cells.size), np.float32)
B = 240
for i in range(0, len(ke), B):
    blk = np.asarray(tx[ke[i:i + B]], dtype=np.float32)
    m, _ = to_1deg(blk, R, Cc, lat25, mask25=land25)
    e5[i:i + B] = m.reshape(m.shape[0], -1)[:, cells]
    if i % (B * 10) == 0:
        print(f"  ERA5 {i}/{len(ke)} {time.time() - t0:.0f}s", flush=True)
be = be.reshape(be.shape[0], -1)[:, cells]
e5[~np.isfinite(be)] = np.nan                       # impose Berkeley's missing days on ERA5
print("missing-day share:", float(np.isnan(be).mean()), flush=True)

# ---- heatwave months -------------------------------------------------------------------------
hw_be, months, t90_be = heat_months(be, times)
hw_e5, _, t90_e5 = heat_months(e5, times)
print("T90 valid:", np.isfinite(t90_be).mean(), np.isfinite(t90_e5).mean(), flush=True)
LA, LO = np.meshgrid(lat1, lon1, indexing="ij")
np.savez(OUT / "heat.npz", hw_be=hw_be, hw_e5=hw_e5, months=months.values, cells=cells,
         lat=LA.ravel()[cells], lon=LO.ravel()[cells], lat1=lat1, lon1=lon1,
         t90_be=t90_be, t90_e5=t90_e5)
# daily fields are kept for the station check (C) and diagnostics
np.save(OUT / "tx_be.npy", be); np.save(OUT / "tx_e5.npy", e5); np.save(OUT / "times.npy", times.astype("int64"))
print("saved", f"{time.time() - t0:.0f}s")
