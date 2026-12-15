"""F step 2: what drives the decline of ERA5 FAO-56 ET0 over South Asia? (R3.4 follow-up)

Pass 1 (extract, slow, USB): daily L1 fields tasmax, tasmin, rs, rl, u2, ea, ps for the AR6 SAS land
cells -> analysis_data/south_asia/l1_sas_<var>.npy (T, n) float32.
Pass 2 (compute): daily ET0 with the pipeline formula (chd.pet.et0_fao56); TEST: monthly sums must
equal the pipeline's L2 PET at those cells. Counterfactuals: one driver group at a time is replaced by
its day-of-year climatology (1950-2025 mean for that calendar day; seasonal cycle kept, interannual
variability and trend removed) and ET0 recomputed:
   temperature (tasmax+tasmin), shortwave (rs), longwave (rl), wind (u2), humidity (ea), pressure (ps).
Contribution of a driver to the ET0 trend ~= trend(actual) - trend(driver held at climatology).
Not additive (non-linear); the residual is reported. Also reports each driver's own trend.
Units: SAS (AR6) and the NWIP box (23-35N, 66-78E). Output: analysis_data/south_asia/et0_drivers.csv
usage: python sas_et0_drivers.py extract | compute
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import config as C
from chd import regions, pet

OUT = ROOT / "analysis_data" / "south_asia"; OUT.mkdir(exist_ok=True)
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
tab = regions.ar6_region_table().set_index("abbrev")
sas_l = np.flatnonzero(E["ar6"] == tab.loc["SAS", "region_index"])        # indices into land cells
cells = E["cell"][sas_l]                                                   # flat 721x1440 indices
r, c = cells // 1440, cells % 1440
r0, r1, c0, c1 = r.min(), r.max() + 1, c.min(), c.max() + 1
VARS = ["tasmax", "tasmin", "rs", "rl", "u2", "ea", "ps"]
YEARS = range(C.YEAR_START, C.YEAR_END + 1)


def extract():
    t0 = time.time()
    T = sum(pd.Timestamp(y, m, 1).days_in_month for y in YEARS for m in range(1, 13))
    mm = {v: np.lib.format.open_memmap(OUT / f"l1_sas_{v}.npy", mode="w+", dtype=np.float32, shape=(T, cells.size)) for v in VARS}
    times = np.empty(T, "datetime64[ns]")
    off = 0
    for y in YEARS:
        for m in range(1, 13):
            z = xr.open_zarr(C.daily_month_zarr(y, m))
            n = z.sizes["time"]
            for v in VARS:
                blk = z[v][:, r0:r1, c0:c1].values
                mm[v][off:off + n] = blk[:, r - r0, c - c0]
            times[off:off + n] = z["time"].values
            off += n
        print(y, f"{time.time() - t0:.0f}s", flush=True)
    for v in VARS:
        mm[v].flush()
    np.save(OUT / "l1_sas_times.npy", times.astype("datetime64[ns]").astype("int64"))
    print("extracted", cells.size, "cells", flush=True)


def compute():
    times = pd.DatetimeIndex(np.load(OUT / "l1_sas_times.npy").astype("datetime64[ns]"))
    F = {v: np.load(OUT / f"l1_sas_{v}.npy") for v in VARS}
    doy = times.dayofyear.values
    clim = {v: np.stack([F[v][doy == d].mean(0) for d in range(1, 367)]) for v in VARS}
    ym = times.year.values * 12 + times.month.values - 1
    um, inv = np.unique(ym, return_inverse=True)

    def monthly_sum(x):
        out = np.zeros((um.size, x.shape[1]))
        np.add.at(out, inv, x)
        return out

    def et0(over=()):
        kw = {v: (clim[v][doy - 1] if v in over else F[v]) for v in VARS}
        return monthly_sum(pet.et0_fao56(kw["tasmax"], kw["tasmin"], kw["rs"], kw["rl"], kw["u2"], kw["ea"], kw["ps"]))

    act = et0()
    l2 = E["PET"][:, sas_l]
    err = np.abs(act - l2).max()
    print(f"TEST monthly ET0 vs pipeline L2 PET: max |diff| = {err:.4f} mm/month (mean PET {l2.mean():.1f})", flush=True)
    groups = {"temperature": ("tasmax", "tasmin"), "shortwave": ("rs",), "longwave": ("rl",), "wind": ("u2",),
              "humidity": ("ea",), "pressure": ("ps",)}
    cf = {g: et0(vs) for g, vs in groups.items()}
    lat = E["lat"][r]; w = np.cos(np.deg2rad(lat))
    lon = E["lon"][c]
    units = {"SAS": np.ones(cells.size, bool), "NWIP": (lat >= 23) & (lat <= 35) & (lon >= 66) & (lon <= 78)}
    yrs = np.arange(C.YEAR_START, C.YEAR_END + 1)
    rows = []
    for u, m in units.items():
        ww = w * m

        def ann(x):
            return x.reshape(len(yrs), 12, -1).sum(1) @ ww / ww.sum()

        A = ann(act)
        k = yrs >= 1979
        tr = lambda s, kk=slice(None): pmk.sens_slope(s[kk]).slope * 10
        rec = dict(unit=u, n_cells=int(m.sum()), et0_mean=A.mean(), et0_tr_full=tr(A), et0_tr79=tr(A, k),
                   et0_tr79_hr_p=pmk.hamed_rao_modification_test(A[k]).p)
        tot79 = 0.0
        for g in groups:
            B = ann(cf[g])
            rec[f"contrib79_{g}"] = tr(A, k) - tr(B, k)
            rec[f"contrib_full_{g}"] = tr(A) - tr(B)
            tot79 += rec[f"contrib79_{g}"]
        rec["residual79"] = rec["et0_tr79"] - tot79
        # each driver's own trend since 1979 (annual mean of the daily field)
        for v in VARS:
            dv = np.stack([F[v][times.year == y].mean(0) for y in yrs]) @ ww / ww.sum()
            rec[f"{v}_tr79"] = tr(dv, k)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "et0_drivers.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
    print(df.T.to_string())


if __name__ == "__main__":
    {"extract": extract, "compute": compute}[sys.argv[1]]()
