"""J step 2: Africa heat check with a third, gauge-based daily Tmax (NOAA CPC Global Unified, 0.5 deg,
1979-; GTS station reports interpolated, cells without nearby stations left missing).

ERA5 (pipeline Tmax from all 24 hours, aggregated to 1 deg, H/tx_e5.npy), Berkeley Earth (H/tx_be.npy) and CPC
(2x2 block mean to the Berkeley 1-deg cells, a 1-deg cell kept only if all four 0.5-deg cells are finite
on the day) on the African 1-deg cells of analysis H, 1979-2023. CPC has no 1961-1990 record, so ALL
THREE use a common 1981-2010 T90 baseline (+-15 d, >= 3-day runs; H/common.heat_months). The union of
missing days is imposed on all three. Cells are kept where CPC is finite on >= 90% of days in 1981-2010
and in each of 1979-2000 and 2001-2023 (a stable-coverage screen; CPC loses African stations over time).
Reports, per African AR6 region and for all kept African cells: annual heatwave-month correlation between
data sets, change 1981-2000 -> 2004-2023, OLS trend 1979-2023 with the AR(1)-adjusted t test (2026-12-02; was
Theil-Sen). Annual series saved to cpc_heat_series.csv.
Output analysis_data/africa/cpc_heat_check.csv (+ cpc_coverage.csv)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(A / "era5_free_1deg")); sys.path.insert(0, str(A / "statistics"))
from common import heat_months
import robust_stats as RS
from chd import regions

DR = ROOT / "analysis_data"; OB = DR / "obs1deg"; OUT = DR / "africa"; OUT.mkdir(exist_ok=True)
H = np.load(OB / "heat.npz"); Dd = np.load(OB / "drought.npz")
cells, lat1d, lon1d = H["cells"], H["lat"], H["lon"]
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev))
AFR = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
reg = np.array([AB.get(int(x), "") if np.isfinite(x) else "" for x in Dd["ar6"]])
af = np.isin(reg, AFR); ai_idx = np.flatnonzero(af)
bt = pd.DatetimeIndex(np.load(OB / "times.npy").astype("datetime64[us]"))
kb = (bt.year >= 1979) & (bt.year <= 2023)
times = bt[kb]
e5 = np.load(OB / "tx_e5.npy", mmap_mode="r")[kb][:, ai_idx].astype(np.float32)
be = np.load(OB / "tx_be.npy", mmap_mode="r")[kb][:, ai_idx].astype(np.float32)
# CPC -> 1-deg cells (lat ascending -89.5.., lon -179.5..)
latc, lonc = lat1d[ai_idx], lon1d[ai_idx]
cp = np.full(e5.shape, np.nan, np.float32); off = 0
for y in range(1979, 2024):
    ds = xr.open_dataset(DR / f"cpc_tmax/tmax.{y}.nc")
    a = ds["tmax"].values                                                    # (T, 360 lat N->S, 720 lon 0..360)
    a = np.roll(a[:, ::-1, :], 360, axis=2)                                  # lat S->N, lon -180..180
    b = a.reshape(a.shape[0], 180, 2, 360, 2)
    ok = np.isfinite(b).all((2, 4)); m = np.where(ok, np.nanmean(b, (2, 4)), np.nan)
    ri = np.floor(latc + 90).astype(int); ci = np.floor(lonc + 180).astype(int) % 360
    cp[off:off + a.shape[0]] = m[:, ri, ci]; off += a.shape[0]
assert off == len(times)
print("CPC loaded", flush=True)
yrs = times.year.values
cov = np.isfinite(cp)
keep = (cov[(yrs >= 1981) & (yrs <= 2010)].mean(0) >= 0.9) & (cov[yrs <= 2000].mean(0) >= 0.9) & (cov[yrs >= 2001].mean(0) >= 0.9)
covrows = [dict(region=r_, n_cells=int((reg[ai_idx] == r_).sum()), kept=int(((reg[ai_idx] == r_) & keep).sum()),
                cpc_finite_1980s=float(cov[(yrs >= 1980) & (yrs < 1990)][:, reg[ai_idx] == r_].mean()),
                cpc_finite_2010s=float(cov[(yrs >= 2010) & (yrs < 2020)][:, reg[ai_idx] == r_].mean())) for r_ in AFR]
pd.DataFrame(covrows).to_csv(OUT / "cpc_coverage.csv", index=False)
print(pd.DataFrame(covrows).to_string(index=False), flush=True)
miss = ~(np.isfinite(e5) & np.isfinite(be) & np.isfinite(cp))
SRC = {}
for nm, x in (("ERA5", e5), ("Berkeley", be), ("CPC", cp)):
    x = x.copy(); x[miss] = np.nan
    hw, months, _ = heat_months(np.ascontiguousarray(x[:, keep]), times.values, base=(1981, 2010))
    my = pd.DatetimeIndex(months).year.values
    SRC[nm] = np.stack([hw[my == y].sum(0) for y in range(1979, 2024)]).astype(float)
uy = np.arange(1979, 2024); w = np.cos(np.deg2rad(latc[keep])); rk = reg[ai_idx][keep]
rows, SER = [], {}
for u in ["Africa (kept cells)"] + AFR:
    m = np.ones(keep.sum(), bool) if u.startswith("Africa") else (rk == u)
    if m.sum() < 5:
        continue
    S = {nm: A_[:, m] @ w[m] / w[m].sum() for nm, A_ in SRC.items()}
    rec = dict(unit=u, n_cells=int(m.sum()), r_e5_cpc=np.corrcoef(S["ERA5"], S["CPC"])[0, 1],
               r_be_cpc=np.corrcoef(S["Berkeley"], S["CPC"])[0, 1], r_e5_be=np.corrcoef(S["ERA5"], S["Berkeley"])[0, 1])
    for nm, s in S.items():
        pdif = RS.period_diff(s, uy, (1981, 2000), (2004, 2023)); o = RS.ols_trend(s)
        rec.update({f"{nm}_change": pdif["diff"], f"{nm}_p_change": pdif["p_diff"], f"{nm}_tr": o["slope"] * 10,
                    f"{nm}_tr_lo": o["lo"] * 10, f"{nm}_tr_hi": o["hi"] * 10, f"{nm}_p": o["p"],
                    f"{nm}_ts_ref": RS.theil_sen(s) * 10})
        SER[f"{u}|{nm}"] = s
    rows.append(rec)
df = pd.DataFrame(rows); df.to_csv(OUT / "cpc_heat_check.csv", index=False)
pd.DataFrame(SER, index=uy).to_csv(OUT / "cpc_heat_series.csv")
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format); print(df.to_string(index=False))
