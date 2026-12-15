"""M step 2: the 1-deg factorial records of analysis H on the common window W1 = 1951-2020.

Heat {ERA5, Berkeley Earth} x drought {ERA5 P-PET, CRU P-PET, GPCC P - CRU PET}, all SPEI-1 calibrated on
1951-2020 (H used 1951-2023 for ERA5/CRU), on the 1-deg cells valid in all three drought sources.
Aggregation to 1 deg exactly as H/build_drought.py. Heat months are window-independent (1961-1990 T90)
and are subset from obs1deg/heat.npz. Periods 1951-1980 vs 1991-2020; trends 1951-2020 and 1979-2020;
acceleration tests within 1979-2020. Output analysis_data/same_window/obs1deg_W1_table.csv, _accel.csv,
obs1deg_W1_series.csv
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(A / "era5_free_1deg")); sys.path.insert(0, str(A / "statistics"))
from chd import spei as S, drylands, regions
from common import stencil_rows_cols, to_1deg
import robust_stats as RS

DR = ROOT / "analysis_data"; OB = DR / "obs1deg"; OUT = DR / "same_window"
Y0, Y1 = 1951, 2020
t0 = time.time()
H = np.load(OB / "heat.npz"); cells, lat1, lon1 = H["cells"], H["lat1"], H["lon1"]
hm = pd.DatetimeIndex(H["months"]); kh = (hm.year >= Y0) & (hm.year <= Y1)


def block_mean(arr, lat_src, k):
    T, ny, nx = arr.shape
    w = np.cos(np.deg2rad(lat_src))[:, None] * np.ones((1, nx))
    a = arr.reshape(T, ny // k, k, nx // k, k); ww = np.broadcast_to(w.reshape(ny // k, k, nx // k, k), a.shape)
    ok = np.isfinite(a)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(ok, a, 0) * ww).sum((2, 4)) / (np.where(ok, ww, 0)).sum((2, 4))


src = {}
E = np.load(DR / "cache/era5_land.npz"); et = pd.DatetimeIndex(E["time"]); k = (et.year >= Y0) & (et.year <= Y1)
lat25 = np.linspace(90, -90, 721); lon25 = -180 + 0.25 * np.arange(1440)
R_, Cc = stencil_rows_cols(lat1, lon1, lat25, lon25)
for v in ("P", "PET"):
    full = np.full((k.sum(), 721 * 1440), np.nan, np.float32); full[:, E["cell"]] = E[v][k]
    out = np.empty((k.sum(), cells.size), np.float32)
    for i in range(0, k.sum(), 120):
        m, _ = to_1deg(full[i:i + 120].reshape(-1, 721, 1440), R_, Cc, lat25)
        out[i:i + 120] = m.reshape(m.shape[0], -1)[:, cells]
    src[f"e5_{v}"] = out; del full
    print("ERA5", v, f"{time.time() - t0:.0f}s", flush=True)
aifull = np.full(721 * 1440, np.nan); aifull[E["cell"]] = E["ai"]
ai1 = to_1deg(aifull.reshape(721, 1440), R_, Cc, lat25)[0].ravel()[cells]
for v in ("pre", "pet"):
    ds = xr.open_dataset(DR / f"cru_ts4.10/cru_ts4.10.1901.2025.{v}.dat.nc").sel(time=slice(f"{Y0}-01-01", f"{Y1}-12-31"))
    a = ds[v].values.astype(np.float32)
    if v == "pet":
        a = a * ds.time.dt.days_in_month.values[:, None, None]
    src[f"cru_{v}"] = block_mean(a, ds.lat.values, 2).reshape(a.shape[0], -1)[:, cells].astype(np.float32)
    print("CRU", v, f"{time.time() - t0:.0f}s", flush=True)
gf = sorted((DR / "gpcc_v2022").glob("full_data_monthly_v2022_*_025.nc"))
ds = xr.open_mfdataset(gf, combine="by_coords").sel(time=slice(f"{Y0}-01-01", f"{Y1}-12-31")).sortby("lat")
src["gpcc_pre"] = block_mean(ds["precip"].values.astype(np.float32), ds.lat.values, 4).reshape(-1, 180 * 360)[:, cells]
print("GPCC", f"{time.time() - t0:.0f}s", flush=True)


def drought(P, PET):
    T, N = P.shape; ok = np.isfinite(P).all(0) & np.isfinite(PET).all(0)
    D = (P - PET).astype(np.float64); m = np.arange(T) % 12
    res = {kk: np.zeros((T, N), bool) for kk in ("actual", "P_only", "PET_only")}; valid = ok.copy()
    for mm in range(12):
        i = m == mm
        xi, al, ka, l2 = S._glo_params(*S._pwm(np.sort(np.where(ok, D[i], 0.0), axis=0)))
        v = np.isfinite(xi) & np.isfinite(al) & np.isfinite(ka) & (al > 0) & (l2 > 0) & (np.abs(ka) < 1); valid &= v
        Pc, Ec = P[i].mean(0), PET[i].mean(0)
        for kk, Dx in (("actual", D[i]), ("P_only", P[i] - Ec), ("PET_only", Pc - PET[i])):
            res[kk][i] = ndtri(np.clip(S._glo_cdf(Dx, xi, al, ka), 1e-6, 1 - 1e-6)) <= -1.0
    return res, valid


DRT, VAL = {}, {}
for name, (pk, ek) in {"e5": ("e5_P", "e5_PET"), "cru": ("cru_pre", "cru_pet"), "gpcc_cruPET": ("gpcc_pre", "cru_pet")}.items():
    DRT[name], VAL[name] = drought(src[pk], src[ek])
common = np.logical_and.reduce(list(VAL.values()))
heat = {"ERA5": H["hw_e5"][kh], "Berkeley": H["hw_be"][kh]}
ny = Y1 - Y0 + 1; yrs = np.arange(Y0, Y1 + 1)
w = np.cos(np.deg2rad(H["lat"]))
like = xr.DataArray(np.zeros((180, 360)), coords={"latitude": lat1, "longitude": lon1}, dims=("latitude", "longitude"))
ar6 = regions.ar6_land_regions(like).values.ravel()[cells]
G = {lab: (ai1 >= drylands.AI_CLASS_EDGES[i]) & (ai1 < drylands.AI_CLASS_EDGES[i + 1]) for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
G["drylands"] = ai1 < 0.65; G["land"] = np.isfinite(ai1)
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev))
for ri, ab in AB.items():
    if (ar6 == ri).sum() >= 15:
        G[ab] = ar6 == ri
cfg = dict(early=(1951, 1980), late=(1991, 2020))
sys.path.insert(0, str(Path(__file__).parent))
from run_common import stats_row
rows, series, acc = [], {}, []
DN = {"e5": "ERA5", "cru": "CRU", "gpcc_cruPET": "GPCC+CRU-PET"}
for dn, fl in DRT.items():
    for hn, hf in heat.items():
        for key in ("actual", "P_only", "PET_only"):
            Ac = (hf & fl[key]).reshape(ny, 12, -1).sum(1).astype(float)
            Ad = fl[key].reshape(ny, 12, -1).sum(1).astype(float)
            for g, m in G.items():
                mm = m & common
                if mm.sum() < 15:
                    continue
                for var, X in (("compound", Ac), ("drought", Ad)):
                    if var == "drought" and hn == "Berkeley":
                        continue
                    y = X[:, mm] @ w[mm] / w[mm].sum()
                    rows.append(dict(heat=hn, drought=DN[dn], key=key, group=g, var=var, n_cells=int(mm.sum()), **stats_row(y, yrs, cfg)))
                    if key == "actual" and g in ("land", "drylands", "humid", "hyper-arid"):
                        series[f"{hn}x{DN[dn]}|{g}|{var}"] = y
                        k = yrs >= 1979
                        sf = RS.supf_hinge(y[k], yrs[k], B=2000, seed=1); qc, qp = RS.quad_ar1(y[k])
                        acc.append(dict(heat=hn, drought=DN[dn], group=g, var=var, supF_break=sf["break_year"], p_supF=sf["p"],
                                        slope_before=sf["slope_before"] * 10, slope_after=sf["slope_after"] * 10, p_quad=qp))
for hn, hf in heat.items():
    Ah = hf.reshape(ny, 12, -1).sum(1).astype(float)
    for g, m in G.items():
        mm = m & common
        if mm.sum() >= 15:
            y = Ah[:, mm] @ w[mm] / w[mm].sum()
            rows.append(dict(heat=hn, drought="-", key="actual", group=g, var="heat", n_cells=int(mm.sum()), **stats_row(y, yrs, cfg)))
            if g == "land":
                series[f"{hn}|land|heat"] = y
pd.DataFrame(rows).to_csv(OUT / "obs1deg_W1_table.csv", index=False)
pd.DataFrame(series, index=yrs).to_csv(OUT / "obs1deg_W1_series.csv")
pd.DataFrame(acc).to_csv(OUT / "obs1deg_W1_accel.csv", index=False)
print("cells common", int(common.sum()), "of", common.size, f"done {time.time() - t0:.0f}s")
