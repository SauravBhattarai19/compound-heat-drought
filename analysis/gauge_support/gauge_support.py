"""Q: does changing station support distort the gauge-based drought counts? (audit item 10; J TODO 2;
AUDIT_REPORT section 4.1 "threshold exceedances and time-varying variance")

CRU TS sets the anomaly to zero (climatology) where no station lies within the correlation decay distance
(450 km for precipitation; Harris et al. 2020); GPCC interpolation likewise damps anomalies in gauge voids.
Lower variance in poorly observed decades lowers the frequency of SPEI <= -1 in those decades, which can
damp or inflate trends in drought-month counts independently of the climate.
1. Support per ERA5 land cell and decade (1950s-2010s): CRU share of months with `stn` > 0 at the 0.5-deg
   cell; GPCC share of months with >= 1 gauge in the enclosing 1-deg block (`numgauge`, 4x4 of 0.25 deg).
   "Stable support" = share >= 0.8 in every decade 1950s-2010s.
2. Variance stationarity: for ERA5, CRU and GPCC SPEI-1 (P - ERA5 ET0, GLO fit 1951-2020, as in M), the
   decadal frequency of |SPEI| >= 1 (both tails; 31.7% if the distribution is stationary). A drop in a
   decade means damped variance in that decade.
3. Compound and drought change and trends (W1, 1951-2020, common cells of M) restricted to stable-support
   cells, ERA5 vs CRU-P vs GPCC-P, by AR6 region and aridity class.
Outputs analysis_data/gauge_support/: support_by_region.csv, exceedance_by_decade.csv, stable_cells_table.csv,
support_cells.npz
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import ndtri
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(A / "alternative_data"))
sys.path.insert(0, str(A / "statistics")); sys.path.insert(0, str(A / "same_window"))
import run_swap as R
import robust_stats as RS
from chd import spei as S
from run_common import stats_row

DR = ROOT / "analysis_data"; OUT = DR / "gauge_support"; OUT.mkdir(exist_ok=True)
t0 = time.time()
LA2 = np.repeat(R.E["lat"], R.E["lon"].size)[R.cell]; LO2 = np.tile(R.E["lon"], R.E["lat"].size)[R.cell]
DECS = list(range(1950, 2020, 10))


def nearest(lat_src, lon_src, valid2d):
    SL, SO = np.meshgrid(lat_src, lon_src, indexing="ij")
    tree = cKDTree(np.column_stack([SL[valid2d], SO[valid2d]]))
    _, nn = tree.query(np.column_stack([LA2, LO2]))
    return np.flatnonzero(valid2d.ravel())[nn]


# ---- 1. support ------------------------------------------------------------------------------------------------
ds = xr.open_dataset(DR / "cru_ts4.10/cru_ts4.10.1901.2025.pre.dat.nc").sel(time=slice("1950-01-01", "2019-12-31"))
stn = ds["stn"]; dec = stn.time.dt.year.values // 10 * 10
cru_dec = np.stack([(stn.values[dec == d] > 0).mean(0) for d in DECS])            # (7, 360, 720)
idx = nearest(ds.lat.values, ds.lon.values, np.isfinite(ds["pre"].isel(time=0).values))
cru_sup = cru_dec.reshape(len(DECS), -1)[:, idx]
print("CRU support", f"{time.time() - t0:.0f}s", flush=True)
gf = sorted((DR / "gpcc_v2022").glob("full_data_monthly_v2022_*_025.nc"))
g = xr.open_mfdataset(gf, combine="by_coords").sel(time=slice("1950-01-01", "2019-12-31")).sortby("lat")
ng = g["numgauge"]; gdec = ng.time.dt.year.values // 10 * 10
blk = []
for d in DECS:
    a = np.nan_to_num(ng.sel(time=gdec == d).values)                                  # (120, 720, 1440)
    b = a.reshape(a.shape[0], 180, 4, 360, 4).sum((2, 4)) > 0                          # >= 1 gauge in the 1-deg block
    blk.append(np.repeat(np.repeat(b.mean(0), 4, 0), 4, 1))                            # back to 0.25 deg
gp = np.stack(blk)
lat_g, lon_g = g.lat.values, g.lon.values
idx_g = nearest(lat_g, lon_g, np.isfinite(g["precip"].isel(time=0).values))
gpcc_sup = gp.reshape(len(DECS), -1)[:, idx_g]
print("GPCC support", f"{time.time() - t0:.0f}s", flush=True)
stable = {"CRU": (cru_sup >= 0.8).all(0), "GPCC": (gpcc_sup >= 0.8).all(0)}
stable["both"] = stable["CRU"] & stable["GPCC"]
np.savez_compressed(OUT / "support_cells.npz", cell=R.cell, decades=np.array(DECS), cru=cru_sup.astype(np.float32),
                    gpcc=gpcc_sup.astype(np.float32), **{f"stable_{k}": v for k, v in stable.items()})
G = R.groups(); rows = []
for gname, gm in G.items():
    w = R.W * gm
    if w.sum() == 0:
        continue
    rec = dict(group=gname)
    for nm, sup in (("CRU", cru_sup), ("GPCC", gpcc_sup)):
        for i, d in enumerate(DECS):
            rec[f"{nm}_{d}s"] = float((sup[i] * w).sum() / w.sum())
        rec[f"{nm}_stable_area"] = float((stable[nm] * w).sum() / w.sum())
    rec["both_stable_area"] = float((stable["both"] * w).sum() / w.sum())
    rows.append(rec)
pd.DataFrame(rows).to_csv(OUT / "support_by_region.csv", index=False)

# ---- 2. two-tailed exceedance frequency by decade ---------------------------------------------------------------
y0, y1 = 1951, 2020
PET, tt = R.window(*R.load("era5_PET"), y0, y1)
exc_rows = []
dec_m = tt.year.values // 10 * 10
for nm, src in (("ERA5", "era5_P"), ("CRU", "cru_pre"), ("GPCC", "gpcc")):
    P, tp = R.window(*R.load(src), y0, y1); assert (tp == tt).all()
    D = (P - PET).astype(np.float64); mo = np.arange(D.shape[0]) % 12
    ex = np.zeros(D.shape, bool); lo = np.zeros(D.shape, bool)
    for mm in range(12):
        i = mo == mm
        xi, a, k, l2 = S._glo_params(*S._pwm(np.sort(np.nan_to_num(D[i]), axis=0)))
        z = ndtri(np.clip(S._glo_cdf(D[i], xi, a, k), 1e-6, 1 - 1e-6))
        ex[i] = np.abs(z) >= 1; lo[i] = z <= -1
    for gname, gm in G.items():
        for sl, base in (("all cells", np.ones_like(gm)), ("stable CRU+GPCC", stable["both"])):
            m = gm & base; w = R.W * m
            if m.sum() < 100:
                continue
            for d in sorted(set(dec_m)):
                k = dec_m == d
                exc_rows.append(dict(data=nm, group=gname, cells=sl, decade=int(d), n_cells=int(m.sum()),
                                     two_tailed=float(ex[k][:, m].mean(0) @ w[m] / w[m].sum()),
                                     lower=float(lo[k][:, m].mean(0) @ w[m] / w[m].sum())))
    print("exceedance", nm, f"{time.time() - t0:.0f}s", flush=True)
    del P, D, ex, lo
ex = pd.DataFrame(exc_rows); ex.to_csv(OUT / "exceedance_by_decade.csv", index=False)

# ---- 3. stable-support cells: W1 compound/drought ----------------------------------------------------------------
C = np.load(DR / "same_window/cells_W1_1951_2020.npz"); common = C["common"]; yrs = C["years"]
cfg = dict(early=(1951, 1980), late=(1991, 2020)); srows = []
for gname, gm in G.items():
    for sl, base in (("common", common), ("stable CRU", common & stable["CRU"]), ("stable GPCC", common & stable["GPCC"]),
                     ("stable both", common & stable["both"])):
        m = gm & base; w = R.W * m
        if m.sum() < 100:
            continue
        for lab in ("ERA5", "CRU-P", "GPCC-P", "CRU-full"):
            for var in ("compound", "drought"):
                y = C[f"{lab}|{var}|actual"] @ w / w.sum()
                srows.append(dict(group=gname, cells=sl, n_cells=int(m.sum()), data=lab, var=var, **stats_row(y, yrs, cfg)))
st = pd.DataFrame(srows); st.to_csv(OUT / "stable_cells_table.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format, "display.max_rows", 300)
sp = pd.DataFrame(rows).set_index("group")
print(sp.loc[["land", "drylands", "SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "SAS", "EAS", "WCE", "CNA", "SAU", "NES", "SAM"],
             ["CRU_1950s", "CRU_1980s", "CRU_2000s", "CRU_2010s", "CRU_stable_area", "GPCC_1980s", "GPCC_2010s", "GPCC_stable_area", "both_stable_area"]].to_string())
print(ex[ex.group.isin(["land", "CAF", "NEAF", "SEAF", "SAS", "WAF"]) & (ex.cells == "all cells")].pivot_table(
    index=["group", "decade"], columns="data", values="two_tailed").to_string())
print(st[st.group.isin(["land", "drylands", "humid", "hyper-arid"]) & (st["var"] == "compound")][
    ["group", "cells", "n_cells", "data", "change", "pct", "ts79", "p79"]].to_string(index=False))
print("done", f"{time.time() - t0:.0f}s")
