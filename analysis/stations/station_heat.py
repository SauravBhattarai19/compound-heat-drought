"""C step 2: heatwave months at GHCN-Daily stations vs ERA5 (and Berkeley) at the station's cell.

Stations: TMAX valid on >= 90% of days in >= 80% of years 1961-2023 (and of each 30-yr half), and
>= 90% of days in the 1961-1990 baseline. Same heatwave definition as the paper (common.heat_months:
T90 1961-1990, +-15 d, >= 3-day runs, >= 1 heatwave day per month). The station's missing days are
imposed on the gridded series and years failing completeness are dropped for both, so the comparison
is like for like. ERA5 = nearest 0.25-deg cell of the pipeline tasmax; Berkeley = the 1-deg cell (if
kept in analysis H). Grid values are areal means and ERA5 Tmax is 6-hourly sampled, so absolute
values differ by construction; heatwave months use each series' own percentile threshold.
Metrics per station (1961-2023): annual heatwave-month correlation, Theil-Sen trend 1979-2023,
change 1994-2023 minus 1961-1990. Aggregation: stations averaged in 2.5-deg boxes, boxes cos-lat
weighted (declusters the dense US network), by aridity class and continent.
Output: analysis_data/stations/heat_stations.csv + printed digest.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE.parent / "era5_free_1deg"))
from common import heat_months

OUT = ROOT / "analysis_data" / "stations"; OUT.mkdir(exist_ok=True)
d = np.load(ROOT / "analysis_data/ghcnd/ghcnd_daily_1951_2023.npz")
t_all = pd.DatetimeIndex(d["times"])
k = (t_all.year >= 1961) & (t_all.year <= 2023)
times, tx = t_all[k], d["tmax"][k]
ids, lat, lon = d["tmax_ids"], d["tmax_lat"], d["tmax_lon"]
yrs = times.year.values
UY = np.arange(1961, 2024)
yok = np.stack([np.isfinite(tx[yrs == y]).mean(0) >= 0.9 for y in UY])            # (63, S)
base = yrs <= 1990
keep = ((np.isfinite(tx[base]).mean(0) >= 0.9) & (yok.mean(0) >= 0.8)
        & (yok[:30].mean(0) >= 0.8) & (yok[-30:].mean(0) >= 0.8))
tx, ids, lat, lon, yok = tx[:, keep], ids[keep], lat[keep], lon[keep], yok[:, keep]
S = keep.sum()
print("stations kept:", S, flush=True)

# ---- ERA5 at the nearest 0.25-deg cell ----------------------------------------------------------
cache = ROOT / ".tasmax_cache" / "1950_2025"
etx = np.load(cache / "tx.npy", mmap_mode="r")
et = pd.DatetimeIndex(np.load(cache / "times_ns.npy").astype("datetime64[ns]"))
ke = np.flatnonzero((et.year >= 1961) & (et.year <= 2023))
assert (et[ke] == times).all()
ri = np.clip(np.rint((90 - lat) / 0.25).astype(int), 0, 720)
ci = np.rint((lon + 180) / 0.25).astype(int) % 1440
e5 = np.empty((len(ke), S), np.float32)
for a in range(0, len(ke), 500):
    blk = np.asarray(etx[ke[a:a + 500]])
    e5[a:a + 500] = blk[:, ri, ci]
e5[np.isnan(tx)] = np.nan

# ---- Berkeley at the 1-deg cell (analysis H cells, 1951-2023) -------------------------------------
H = np.load(ROOT / "analysis_data/obs1deg/heat.npz")
_bt = np.load(ROOT / "analysis_data/obs1deg/times.npy")
# build_heat.py saved int64 of a datetime64[us] array (pandas>=2 non-ns unit), not ns
bt = pd.DatetimeIndex(_bt.astype("datetime64[us]"))
assert bt[0] == pd.Timestamp("1951-01-01") and bt[-1] == pd.Timestamp("2023-12-31")
be_all = np.load(ROOT / "analysis_data/obs1deg/tx_be.npy", mmap_mode="r")
cid = (np.floor(lat + 90).astype(int).clip(0, 179)) * 360 + (np.floor(lon + 180).astype(int) % 360)
pos = {c: i for i, c in enumerate(H["cells"])}
has_be = np.array([c in pos for c in cid])
kb = np.flatnonzero((bt.year >= 1961) & (bt.year <= 2023))
be = np.full((len(ke), S), np.nan, np.float32)
be[:, has_be] = np.asarray(be_all[kb][:, [pos[c] for c in cid[has_be]]])
be[np.isnan(tx)] = np.nan

# ---- heatwave months and annual counts --------------------------------------------------------------
def annual(series):
    hw, months, _ = heat_months(np.ascontiguousarray(series), times.values)
    my = pd.DatetimeIndex(months).year.values
    A = np.stack([hw[my == y].sum(0) for y in UY]).astype(float)
    A[~yok] = np.nan
    return A

A_st, A_e5, A_be = annual(tx), annual(e5), annual(be)
A_be[:, ~has_be] = np.nan
print("heat months computed", flush=True)


def stats(A):
    tr, ch = np.full(S, np.nan), np.full(S, np.nan)
    k79 = UY >= 1979
    for s in range(S):
        y = A[:, s]
        if np.isfinite(y).sum() < 40:
            continue
        m = k79 & np.isfinite(y)
        tr[s] = pmk.sens_slope(y[m]).slope * 10 if m.sum() >= 30 else np.nan
        ch[s] = np.nanmean(y[-30:]) - np.nanmean(y[:30])
    return tr, ch


tr_st, ch_st = stats(A_st); tr_e5, ch_e5 = stats(A_e5); tr_be, ch_be = stats(A_be)
r_e5 = np.array([np.corrcoef(A_st[np.isfinite(A_st[:, s]), s], A_e5[np.isfinite(A_st[:, s]), s])[0, 1] for s in range(S)])
r_be = np.array([np.corrcoef(A_st[np.isfinite(A_be[:, s]), s], A_be[np.isfinite(A_be[:, s]), s])[0, 1]
                 if np.isfinite(A_be[:, s]).sum() > 30 else np.nan for s in range(S)])

# aridity class at the station cell (0.25-deg AI)
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
aif = np.full(721 * 1440, np.nan); aif[E["cell"]] = E["ai"]
ai = aif[ri * 1440 + ci]
cls = pd.cut(ai, [-1, 0.05, 0.2, 0.5, 0.65, 1e9], labels=["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid"]).astype(str)
cont = np.where(pd.Series(ids).str[:2].isin(["US", "CA"]), "N America", "other")
df = pd.DataFrame(dict(id=ids, lat=lat, lon=lon, ai=ai, cls=cls, us=pd.Series(ids).str.startswith("US").values,
                       r_e5=r_e5, r_be=r_be, tr_st=tr_st, tr_e5=tr_e5, tr_be=tr_be,
                       ch_st=ch_st, ch_e5=ch_e5, ch_be=ch_be))
df.to_csv(OUT / "heat_stations.csv", index=False)


def boxmean(sub, cols):
    b = sub.assign(by=(np.floor(sub.lat / 2.5)), bx=(np.floor(sub.lon / 2.5)))
    g = b.groupby(["by", "bx"])[cols + ["lat"]].mean()
    w = np.cos(np.deg2rad(g["lat"]))
    return {c: float(np.average(g[c].dropna(), weights=w[g[c].notna()])) if g[c].notna().any() else np.nan for c in cols}, len(g)


pd.set_option("display.width", 200, "display.float_format", "{:.3g}".format)
rows = []
for name, sub in [("all", df), ("non-US", df[~df.us])] + [(c, df[df.cls == c]) for c in ["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid"]]:
    sub = sub.dropna(subset=["tr_st", "tr_e5"])
    if len(sub) < 5:
        continue
    m, nb = boxmean(sub, ["tr_st", "tr_e5", "tr_be", "ch_st", "ch_e5", "ch_be", "r_e5", "r_be"])
    rows.append(dict(group=name, n_stations=len(sub), n_boxes=nb, **m,
                     sign_agree_e5=float((np.sign(sub.tr_st) == np.sign(sub.tr_e5)).mean()),
                     corr_trend_e5=float(np.corrcoef(sub.tr_st, sub.tr_e5)[0, 1]),
                     median_r_e5=float(sub.r_e5.median())))
print(pd.DataFrame(rows).to_string(index=False))
