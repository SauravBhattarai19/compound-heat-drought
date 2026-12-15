"""H step 2: monthly SPEI-1 drought on the same 1-deg cells, from three water balances:
  e5          ERA5 P - ERA5 FAO-56 PM PET (the submitted inputs, aggregated to 1 deg)
  cru         CRU TS 4.10 P - CRU TS 4.10 PET (FAO-56 PM)            -- independent of ERA5
  gpcc_cruPET GPCC FDM v2022 P - CRU TS 4.10 PET, 1951-2020          -- independent of ERA5
Each fitted per cell and calendar month over its own window with the submitted GLO/L-moment code;
drought = SPEI-1 <= -1; also the P-only and PET-only counterfactual balances (same fitted CDF).
Aggregation to 1 deg: ERA5 area-weighted stencil over land cells; CRU 2x2 and GPCC 4x4 cos-weighted
block means of land cells (both grids nest exactly in the 1-deg cells).
Also writes the 1-deg aridity index (area mean of the 0.25-deg AI over land) and AR6 region.
Output: analysis_data/obs1deg/drought.npz
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import ndtri

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
from chd import spei as S, regions
from common import stencil_rows_cols, to_1deg

DR = ROOT / "analysis_data"
OUT = DR / "obs1deg"
H = np.load(OUT / "heat.npz")
cells, lat1, lon1 = H["cells"], H["lat1"], H["lon1"]
t0 = time.time()


def block_mean(arr, lat_src, k):
    """(T, nlat, nlon) on a grid nesting k x k into 1-deg cells, lat ASCENDING from -90 -> (T, 180, 360)."""
    T, ny, nx = arr.shape
    w = np.cos(np.deg2rad(lat_src))[:, None] * np.ones((1, nx))
    a = arr.reshape(T, ny // k, k, nx // k, k)
    ww = np.broadcast_to(w.reshape(ny // k, k, nx // k, k), a.shape)
    ok = np.isfinite(a)
    num = (np.where(ok, a, 0) * ww).sum((2, 4)); den = (np.where(ok, ww, 0)).sum((2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def months_of(t):
    return pd.to_datetime(pd.DatetimeIndex(t).strftime("%Y-%m-01"))


# ---- ERA5 P, PET -> 1 deg ------------------------------------------------------------------------
E = np.load(DR / "cache" / "era5_land.npz")
et = months_of(E["time"])
k = (et.year >= 1951) & (et.year <= 2023)
lat25 = np.linspace(90, -90, 721); lon25 = -180 + 0.25 * np.arange(1440)
R, Cc = stencil_rows_cols(lat1, lon1, lat25, lon25)
src = {}
for v in ("P", "PET"):
    full = np.full((k.sum(), 721 * 1440), np.nan, np.float32)
    full[:, E["cell"]] = E[v][k]
    out = np.empty((k.sum(), cells.size), np.float32)
    for i in range(0, k.sum(), 120):
        m, _ = to_1deg(full[i:i + 120].reshape(-1, 721, 1440), R, Cc, lat25)
        out[i:i + 120] = m.reshape(m.shape[0], -1)[:, cells]
    src[f"e5_{v}"] = (out, et[k])
    print("ERA5", v, f"{time.time() - t0:.0f}s", flush=True)
aifull = np.full(721 * 1440, np.nan); aifull[E["cell"]] = E["ai"]
ai1, _ = to_1deg(aifull.reshape(721, 1440), R, Cc, lat25)
ai1 = ai1.ravel()[cells]

# ---- CRU (0.5 deg, lat ascending) -------------------------------------------------------------------
for v in ("pre", "pet"):
    ds = xr.open_dataset(DR / f"cru_ts4.10/cru_ts4.10.1901.2025.{v}.dat.nc").sel(time=slice("1951-01-01", "2023-12-31"))
    a = ds[v].values.astype(np.float32)
    if v == "pet":
        a = a * ds.time.dt.days_in_month.values[:, None, None]
    assert ds.lat.values[0] < 0 and ds.lat.size == 360
    m = block_mean(a, ds.lat.values, 2).reshape(a.shape[0], -1)[:, cells]
    src[f"cru_{v}"] = (m.astype(np.float32), months_of(ds.time.values))
    print("CRU", v, f"{time.time() - t0:.0f}s", flush=True)

# ---- GPCC (0.25 deg, lat descending) ----------------------------------------------------------------
gf = sorted((DR / "gpcc_v2022").glob("full_data_monthly_v2022_*_025.nc"))
ds = xr.open_mfdataset(gf, combine="by_coords").sel(time=slice("1951-01-01", "2020-12-31")).sortby("lat")
a = ds["precip"].values.astype(np.float32)
m = block_mean(a, ds.lat.values, 4).reshape(a.shape[0], -1)[:, cells]
src["gpcc_pre"] = (m, months_of(ds.time.values))
print("GPCC", f"{time.time() - t0:.0f}s", flush=True)


def spei_drought(P, PET):
    T, N = P.shape
    ok = np.isfinite(P).all(0) & np.isfinite(PET).all(0)
    D = (P - PET).astype(np.float64)
    m = np.arange(T) % 12
    res = {kk: np.zeros((T, N), bool) for kk in ("actual", "P_only", "PET_only")}
    valid = ok.copy()
    for mm in range(12):
        idx = m == mm
        xi, al, ka, l2 = S._glo_params(*S._pwm(np.sort(np.where(ok, D[idx], 0.0), axis=0)))
        v = np.isfinite(xi) & np.isfinite(al) & np.isfinite(ka) & (al > 0) & (l2 > 0) & (np.abs(ka) < 1)
        valid &= v
        Pc, Ec = P[idx].mean(0), PET[idx].mean(0)
        for kk, Dx in (("actual", D[idx]), ("P_only", P[idx] - Ec), ("PET_only", Pc - PET[idx])):
            z = ndtri(np.clip(S._glo_cdf(Dx, xi, al, ka), 1e-6, 1 - 1e-6))
            res[kk][idx] = z <= -1.0
    return res, valid


out = {"cells": cells, "ai": ai1}
for name, (pk, ek, y1) in {"e5": ("e5_P", "e5_PET", 2023), "cru": ("cru_pre", "cru_pet", 2023),
                           "gpcc_cruPET": ("gpcc_pre", "cru_pet", 2020)}.items():
    P, tp = src[pk]; PET, te = src[ek]
    kp, ke = tp.year <= y1, te.year <= y1
    assert (tp[kp] == te[ke]).all()
    res, valid = spei_drought(P[kp], PET[ke])
    for kk, v in res.items():
        out[f"{name}_{kk}"] = v
    out[f"{name}_valid"] = valid
    out[f"{name}_months"] = tp[kp].values
    print(name, "valid cells", valid.mean(), f"{time.time() - t0:.0f}s", flush=True)
like = xr.DataArray(np.zeros((180, 360)), coords={"latitude": lat1, "longitude": lon1}, dims=("latitude", "longitude"))
out["ar6"] = regions.ar6_land_regions(like).values.ravel()[cells]
np.savez_compressed(OUT / "drought.npz", **out)
print("saved", f"{time.time() - t0:.0f}s")
