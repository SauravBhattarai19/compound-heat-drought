"""F step 5 (2026-11-16): how much do ERA5's humidity-trend errors change drought and compound months, wherever
HadISDH and ERA5 differ? Generalises Part 2 of hadisdh_humidity.py (South Asia only) to every unit.

hadisdh_humidity.py found ERA5 - HadISDH vapour-pressure trend differences that are significant in 10 of 50 AR6
regions, of both signs: ERA5 rises too slowly in the Sahara (SAH, 60% of the station rate), the Mediterranean (MED,
60%), central Australia (CAU), Greenland/Iceland and several northern regions; too fast in South Asia (SAS, 142%),
north-western South America and north-western North America. Over land and in every aridity class the differences
are not significant.

For each unit, f = HadISDH / ERA5 vapour-pressure trend (1979-2024, identical 5-deg footprint; range from the CI of
the difference-series trend, f = 1 - diff/ERA5). PET_f = PET_lf_humidity + f (PET_actual - PET_lf_humidity) is ERA5
FAO-56 PET with its low-frequency humidity change rescaled to the station rate (ET0 is linear in ea; f > 1 is a
valid extrapolation), from O's monthly_pet_cf.npz on the 0.5-deg land subsample. SPEI-1 through the GLO fit to the
ACTUAL D; heat = ERA5 heatwave months. TEST: f = 1 reproduces O's 'actual' rows for every unit O reports.
Output: analysis_data/south_asia/hadisdh_scaled_units.csv
Run from the repo root: python3 -P analysis/south_asia/hadisdh_scaled_units.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis/statistics"))
import robust_stats as RS
import config as C
from chd import regions, drylands, spei as S

DR = ROOT / "analysis_data"; OD = DR / "et0_drivers"; OUT = DR / "south_asia"
E = np.load(DR / "cache/era5_land.npz"); SUB = np.load(OD / "l1_sub_index.npy")
cells = E["cell"][SUB]; lat = E["lat"][cells // 1440]; lon = E["lon"][cells % 1440]; wc = np.cos(np.deg2rad(lat))
ai = E["ai"][SUB]; ar6 = E["ar6"][SUB]
cmp_ = pd.read_csv(OUT / "hadisdh_compare_units.csv"); cmp_ = cmp_[cmp_["var"] == "e"]
tr = cmp_.pivot_table(index="unit", columns="data", values="tr")
lo = cmp_[cmp_.data == "ERA5 - HadISDH"].set_index("unit")[["tr_lo", "tr_hi", "p"]]
tab = regions.ar6_region_table().set_index("abbrev")


def mask(u):
    if u == "land": return np.ones(SUB.size, bool)
    if u == "drylands": return ai < 0.65
    if u == "humid": return ai >= 0.65
    if u == "NWIP": return (lat >= 23) & (lat <= 35) & (lon >= 66) & (lon <= 78)
    if u in drylands.AI_CLASS_LABELS:
        i = drylands.AI_CLASS_LABELS.index(u); return (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
    return ar6 == tab.loc[u, "region_index"]


# SAS is always included (2026-12-02: with OLS its ERA5 - HadISDH difference is no longer significant, p = 0.08)
units = ["land", "drylands", "humid"] + list(drylands.AI_CLASS_LABELS) + ["SAS", "NWIP"] + sorted(lo.index[(lo.p < 0.05)].tolist()) + ["ARP", "WCA", "EAS"]
units = list(dict.fromkeys(u for u in units if u in tr.index))
Z = np.load(OD / "monthly_pet_cf.npz"); assert (Z["sub"] == SUB).all()
Pa = Z["actual"].astype(np.float64); Ph = Z["lf_humidity"].astype(np.float64)
P = E["P"][:, SUB].astype(np.float64); heat = E["heat"][:, SUB]
D = P - Pa; mo = np.arange(D.shape[0]) % 12; ny = D.shape[0] // 12; uy = np.arange(C.YEAR_START, C.YEAR_START + ny)
FIT = []
for m_ in range(12):
    FIT.append(S._glo_params(*S._pwm(np.sort(D[mo == m_], axis=0)))[:3])
ref = pd.read_csv(OD / "drought_driver_trends.csv").set_index(["unit", "variant"])
rows = []
for u in units:
    m = mask(u); idx = np.flatnonzero(m); ww = wc[idx]
    er = tr.loc[u, "ERA5"]; d, dlo, dhi = tr.loc[u, "ERA5 - HadISDH"], lo.loc[u, "tr_lo"], lo.loc[u, "tr_hi"]
    fs = {"ERA5 (f=1)": 1.0, "HadISDH": 1 - d / er, "HadISDH lo": 1 - dhi / er, "HadISDH hi": 1 - dlo / er}
    for k, f in fs.items():
        dr = np.zeros((D.shape[0], idx.size), bool)
        for m_ in range(12):
            i = mo == m_; xi, al, ka = (a[idx] for a in FIT[m_])
            Dx = P[i][:, idx] - (Ph[i][:, idx] + f * (Pa[i][:, idx] - Ph[i][:, idx]))
            dr[i] = ndtri(np.clip(S._glo_cdf(Dx, xi, al, ka), 1e-6, 1 - 1e-6)) <= C.DROUGHT_THRESHOLD
        for var, X in (("drought", dr), ("compound", dr & heat[:, idx])):
            y = X.reshape(ny, 12, -1).sum(1) @ ww / ww.sum()
            pdf = RS.period_diff(y, uy, (1950, 1979), (1996, 2025)); t79 = RS.trend_tests(y[uy >= 1979], bb=False)
            rows.append(dict(unit=u, case=k, f=f, era5_e_tr=er, diff_tr=d, diff_p=lo.loc[u, "p"], var=var, change=pdf["diff"],
                             change_lo=pdf["diff_lo"], change_hi=pdf["diff_hi"], p_change=pdf["p_diff"], tr79=t79["ts"] * 10, p79=t79["p_trend"]))
            if f == 1.0 and (u, "actual") in ref.index:                                       # TEST vs O
                assert abs(ref.loc[(u, "actual"), f"{var}_change"] - pdf["diff"]) < 1e-6, (u, var)
    print("done", u, flush=True)
print("TEST passed: f = 1 reproduces O's 'actual' drought and compound changes for every unit O reports")
df = pd.DataFrame(rows); df.to_csv(OUT / "hadisdh_scaled_units.csv", index=False)
base = df[df.case == "ERA5 (f=1)"].set_index(["unit", "var"])["change"]
df["change_vs_era5_pct"] = [100 * (r.change - base[(r.unit, r["var"])]) / abs(base[(r.unit, r["var"])]) for _, r in df.iterrows()]
df.to_csv(OUT / "hadisdh_scaled_units.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format, "display.max_rows", 300)
piv = df[df.case.isin(["ERA5 (f=1)", "HadISDH"])].pivot_table(index=["unit", "var"], columns="case", values=["change", "p_change"])
piv["f"] = df[df.case == "HadISDH"].groupby(["unit", "var"])["f"].first(); piv["diff_p"] = df.groupby(["unit", "var"])["diff_p"].first()
print(piv.to_string())
