"""F step 3 (pending item; R3.4): does station-based vapour pressure also rise over South Asia?

The ERA5 FAO-56 ET0 decline over SAS since 1979 is carried mainly by rising humidity (actual vapour
pressure ea; sas_et0_drivers.py: -22.6 of -22.7 mm/yr per decade). CRU TS PET is flat there. Compare
the 1979-2025 trends of CRU TS 4.10 vapour pressure (vap, hPa; station-based where stations exist,
partly synthesised from temperature elsewhere) and cloud cover (cld) with ERA5 ea (from the SAS L1
extraction of sas_et0_drivers.py) and ERA5 shortwave, for AR6 SAS and the NW India-Pakistan box, and the
share of months with vap station support (CRU `stn`). Output analysis_data/south_asia/sas_cru_vap.csv
"""
import gzip
import shutil
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis/statistics"))
import robust_stats as RS
from chd import regions

DR = ROOT / "analysis_data"; OUT = DR / "south_asia"
E = np.load(DR / "cache/era5_land.npz")
tab = regions.ar6_region_table().set_index("abbrev")
sas_l = np.flatnonzero(E["ar6"] == tab.loc["SAS", "region_index"])
cells = E["cell"][sas_l]; r, c = cells // 1440, cells % 1440
lat, lon = E["lat"][r], E["lon"][c]; w = np.cos(np.deg2rad(lat))
units = {"SAS": np.ones(cells.size, bool), "NWIP": (lat >= 23) & (lat <= 35) & (lon >= 66) & (lon <= 78)}
yrs = np.arange(1950, 2026); k79 = yrs >= 1979
rows = []
for v in ("vap", "cld", "tmp"):
    gz = DR / f"cru_ts4.10/cru_ts4.10.1901.2025.{v}.dat.nc.gz"; nc = gz.with_suffix("")
    if not nc.exists():
        with gzip.open(gz, "rb") as fi, open(nc, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 24)
    ds = xr.open_dataset(nc).sel(time=slice("1950-01-01", "2025-12-31"))
    x = ds[v].sel(lat=xr.DataArray(lat, dims="n"), lon=xr.DataArray(lon, dims="n"), method="nearest").values   # (912, n)
    st = (ds["stn"].sel(lat=xr.DataArray(lat, dims="n"), lon=xr.DataArray(lon, dims="n"), method="nearest").values > 0) if "stn" in ds else None
    A = x.reshape(76, 12, -1).mean(1)
    for u, m in units.items():
        m = m & np.isfinite(A).all(0)                       # CRU is NaN at a few coastal SAS cells
        s = A[:, m] @ w[m] / w[m].sum(); t = RS.trend_tests(s[k79], bb=False)
        rec = dict(var=f"CRU {v}", unit=u, mean=float(s.mean()), ts79_per_dec=t["ts"] * 10, pct79_per_dec=100 * t["ts"] * 10 / s.mean(), p79=t["p_trend"])
        if st is not None:
            sm = st.reshape(76, 12, -1).mean(1)[:, m] @ w[m] / w[m].sum()
            rec["n_cells"] = int(m.sum())
            rec.update(stn_support_1980s=float(sm[30:40].mean()), stn_support_2010s=float(sm[60:70].mean()))
        rows.append(rec)
F = {v: np.load(OUT / f"l1_sas_{v}.npy", mmap_mode="r") for v in ("ea", "rs", "tasmax", "tasmin")}
tt = pd.DatetimeIndex(np.load(OUT / "l1_sas_times.npy").astype("datetime64[ns]"))
for v, scale, lab in (("ea", 10.0, "ERA5 ea (hPa)"), ("rs", 1.0, "ERA5 rs (MJ/m2/d)"), ("tasmax", 1.0, "ERA5 tasmax"), ("tasmin", 1.0, "ERA5 tasmin")):
    A = np.stack([np.asarray(F[v][tt.year == y]).mean(0) for y in yrs]) * scale
    for u, m in units.items():
        s = A[:, m] @ w[m] / w[m].sum(); t = RS.trend_tests(s[k79], bb=False)
        rows.append(dict(var=lab, unit=u, mean=float(s.mean()), ts79_per_dec=t["ts"] * 10, pct79_per_dec=100 * t["ts"] * 10 / s.mean(), p79=t["p_trend"]))
df = pd.DataFrame(rows); df.to_csv(OUT / "sas_cru_vap.csv", index=False)
pd.set_option("display.width", 220, "display.float_format", "{:.4g}".format); print(df.to_string(index=False))
