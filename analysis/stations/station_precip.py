"""C step 3: precipitation, drought and compound months at GHCN-Daily stations vs ERA5 at the cell.

(1) Wang et al. (2026) at point scale: Theil-Sen trend of annual precipitation 1980-2023 at the
    station and in ERA5 (nearest 0.25-deg land cell), on the same complete years; ERA5 minus station.
(2) Drought months: SPEI-1 (submitted GLO/L-moment method) from STATION P and the ERA5 FAO-56 PET of
    the cell, vs SPEI-1 from ERA5 P and the same PET -- both fitted over exactly the same valid months
    (1961-2023), so only the precipitation differs.
(3) Compound months where the station also passed the TMAX screen: station heat x station-P drought
    vs ERA5 heat (station missing days imposed) x ERA5 drought.
Station screen (PRCP): a month is valid if >= 90% of its days are valid; station kept if >= 80% of
months 1961-2023 are valid and of each 30-yr half. A year is used for annual totals/counts only if all
12 months are valid (for both series). Aggregation: 2.5-deg box means, cos-lat weighted.
Output: analysis_data/stations/precip_stations.csv + printed digest.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk
from scipy.special import ndtri
from scipy.spatial import cKDTree

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE.parent / "era5_free_1deg"))
from chd import spei as S
from chd import regions
from common import heat_months

OUT = ROOT / "analysis_data" / "stations"
d = np.load(ROOT / "analysis_data/ghcnd/ghcnd_daily_1951_2023.npz")
t_all = pd.DatetimeIndex(d["times"])
kd = (t_all.year >= 1961)
times, pr = t_all[kd], d["prcp"][kd]
ids, lat, lon = d["prcp_ids"], d["prcp_lat"], d["prcp_lon"]
ym = times.year.values * 12 + times.month.values - 1
um = np.unique(ym)
months = pd.to_datetime([f"{u // 12}-{u % 12 + 1:02d}-01" for u in um])
mi = np.searchsorted(um, ym)
nday = np.bincount(mi)
valid_days = np.zeros((len(um), pr.shape[1])); tot = np.zeros((len(um), pr.shape[1]))
np.add.at(valid_days, mi, np.isfinite(pr)); np.add.at(tot, mi, np.nan_to_num(pr))
mok = valid_days / nday[:, None] >= 0.9
Pst = np.where(mok, tot / np.maximum(valid_days, 1) * nday[:, None], np.nan)   # scale to full month
half = len(um) // 2
keep = (mok.mean(0) >= 0.8) & (mok[:half].mean(0) >= 0.8) & (mok[half:].mean(0) >= 0.8)
Pst, mok, ids, lat, lon = Pst[:, keep], mok[:, keep], ids[keep], lat[keep], lon[keep]
NS = keep.sum()
print("PRCP stations kept:", NS, flush=True)

# ---- ERA5 P and PET at the nearest land cell ----------------------------------------------------
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
et = pd.DatetimeIndex(E["time"]); ke = (et.year >= 1961) & (et.year <= 2023)
assert (et[ke] == months).all()
LA = np.repeat(E["lat"], E["lon"].size)[E["cell"]]; LO = np.tile(E["lon"], E["lat"].size)[E["cell"]]
dist, nn = cKDTree(np.column_stack([LA, LO])).query(np.column_stack([lat, lon]))
near = dist <= 0.36                                                                  # within ~1 cell
Pe, PET = E["P"][ke][:, nn], E["PET"][ke][:, nn]
ai = E["ai"][nn]
ar6 = E["ar6"][nn]
mon = months.month.values


def spei_drought(P, PETx, ok):
    """Per station and calendar month, GLO fit on the valid months only -> drought bool (T, S)."""
    D = P - PETx
    out = np.zeros(D.shape, bool)
    for s in range(D.shape[1]):
        for m in range(1, 13):
            idx = (mon == m) & ok[:, s]
            x = np.sort(D[idx, s])
            if x.size < 20:
                continue
            xi, al, ka, l2 = S._glo_params(*S._pwm(x[:, None]))
            if not (np.isfinite(xi) & (al > 0) & (l2 > 0) & (np.abs(ka) < 1)).all():
                continue
            z = ndtri(np.clip(S._glo_cdf(D[idx, s], xi, al, ka), 1e-6, 1 - 1e-6))
            out[np.flatnonzero(idx), s] = z[:, 0] <= -1.0 if z.ndim > 1 else z <= -1.0
    return out


ok = mok & np.isfinite(Pe) & np.isfinite(PET)
dr_st = spei_drought(np.where(ok, Pst, np.nan), PET, ok)
dr_e5 = spei_drought(np.where(ok, Pe, np.nan), PET, ok)
print("drought computed", flush=True)

UY = np.arange(1961, 2024)
yrs_m = months.year.values
yfull = np.stack([ok[yrs_m == y].all(0) for y in UY])                              # (63, S)


def annual(X, how="sum"):
    A = np.stack([X[yrs_m == y].sum(0) for y in UY]).astype(float)
    A[~yfull] = np.nan
    return A


AP_st, AP_e5 = annual(np.where(ok, Pst, 0)), annual(np.where(ok, Pe, 0))
AD_st, AD_e5 = annual(dr_st), annual(dr_e5)


def trend(A, y0=1979, min_n=30):
    k = UY >= y0
    out = np.full(A.shape[1], np.nan)
    for s in range(A.shape[1]):
        y = A[k, s]; m = np.isfinite(y)
        if m.sum() >= min_n:
            out[s] = pmk.sens_slope(y[m]).slope * 10
    return out


rec = dict(id=ids, lat=lat, lon=lon, ai=ai, near=near,
           Pmean_st=np.nanmean(AP_st, 0), Pmean_e5=np.nanmean(AP_e5, 0),
           Ptr80_st=trend(AP_st, 1980), Ptr80_e5=trend(AP_e5, 1980),
           Dtr_st=trend(AD_st), Dtr_e5=trend(AD_e5),
           Dch_st=np.nanmean(AD_st[-30:], 0) - np.nanmean(AD_st[:30], 0),
           Dch_e5=np.nanmean(AD_e5[-30:], 0) - np.nanmean(AD_e5[:30], 0))

# ---- compound where the station also passed the TMAX screen -------------------------------------------
hs = pd.read_csv(OUT / "heat_stations.csv")
both = np.isin(ids, hs.id.values)
print("stations with TMAX and PRCP:", both.sum(), flush=True)
dt = np.load(ROOT / "analysis_data/ghcnd/ghcnd_daily_1951_2023.npz")
tid = list(dt["tmax_ids"])
cols = [tid.index(s) for s in ids[both]]
kt = pd.DatetimeIndex(dt["times"]).year >= 1961
tx_st = dt["tmax"][kt][:, cols]
cache = ROOT / ".tasmax_cache" / "1950_2025"
etx = np.load(cache / "tx.npy", mmap_mode="r")
ett = pd.DatetimeIndex(np.load(cache / "times_ns.npy").astype("datetime64[ns]"))
kk = np.flatnonzero((ett.year >= 1961) & (ett.year <= 2023))
ri = np.clip(np.rint((90 - lat[both]) / 0.25).astype(int), 0, 720); ci = np.rint((lon[both] + 180) / 0.25).astype(int) % 1440
tx_e5 = np.empty_like(tx_st)
for a in range(0, len(kk), 500):
    tx_e5[a:a + 500] = np.asarray(etx[kk[a:a + 500]])[:, ri, ci]
tx_e5[np.isnan(tx_st)] = np.nan
hw_st, hm, _ = heat_months(np.ascontiguousarray(tx_st), times.values)
hw_e5, _, _ = heat_months(np.ascontiguousarray(tx_e5), times.values)
assert (pd.DatetimeIndex(hm) == months).all()
# years must also be TMAX-complete (>= 90% days) for the compound comparison
ty = pd.DatetimeIndex(times).year.values
tyok = np.stack([np.isfinite(tx_st[ty == y]).mean(0) >= 0.9 for y in UY])
AC_st = annual(np.where(np.zeros_like(ok), 0, 0)[:, :0]) if False else None
C_st = np.stack([(hw_st & dr_st[:, both])[yrs_m == y].sum(0) for y in UY]).astype(float)
C_e5 = np.stack([(hw_e5 & dr_e5[:, both])[yrs_m == y].sum(0) for y in UY]).astype(float)
bad = ~(yfull[:, both] & tyok)
C_st[bad] = np.nan; C_e5[bad] = np.nan
for key, A in (("Ctr_st", C_st), ("Ctr_e5", C_e5)):
    rec[key] = np.full(NS, np.nan); rec[key][both] = trend(A)
for key, A in (("Cch_st", C_st), ("Cch_e5", C_e5)):
    rec[key] = np.full(NS, np.nan); rec[key][both] = np.nanmean(A[-30:], 0) - np.nanmean(A[:30], 0)
df = pd.DataFrame(rec)
df["cls"] = pd.cut(df.ai, [-1, 0.05, 0.2, 0.5, 0.65, 1e9], labels=["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid"]).astype(str)
tab = regions.ar6_region_table(); ab = dict(zip(tab.region_index, tab.abbrev))
df["ar6"] = [ab.get(int(x), "") if np.isfinite(x) else "" for x in ar6]
df["us"] = df.id.str.startswith("US")
df.to_csv(OUT / "precip_stations.csv", index=False)


def box(sub, cols):
    b = sub.assign(by=np.floor(sub.lat / 2.5), bx=np.floor(sub.lon / 2.5)).groupby(["by", "bx"])[cols + ["lat"]].mean()
    w = np.cos(np.deg2rad(b.lat))
    return {c: float(np.average(b[c].dropna(), weights=w[b[c].notna()])) if b[c].notna().any() else np.nan for c in cols} | {"boxes": len(b)}


AFR = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
groups = [("all", df), ("non-US", df[~df.us]), ("Africa", df[df.ar6.isin(AFR)]),
          ("S America", df[df.ar6.isin(["NWS", "NSA", "SAM", "NES", "SWS", "SES", "SSA"])]),
          ("E Asia", df[df.ar6.isin(["EAS"])]), ("S Asia", df[df.ar6 == "SAS"]),
          ("drylands non-US", df[(df.ai < 0.65) & ~df.us]), ("humid non-US", df[(df.ai >= 0.65) & ~df.us])]
rows = []
for name, sub in groups:
    sub = sub[sub.near]
    if len(sub) < 5:
        continue
    m = box(sub, ["Ptr80_st", "Ptr80_e5", "Pmean_st", "Pmean_e5", "Dtr_st", "Dtr_e5", "Dch_st", "Dch_e5",
                  "Ctr_st", "Ctr_e5", "Cch_st", "Cch_e5"])
    rows.append(dict(group=name, n=len(sub), n_compound=int(sub.Ctr_st.notna().sum()), **m))
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
print(pd.DataFrame(rows).to_string(index=False))
