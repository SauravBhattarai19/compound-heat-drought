"""F: South Asia anomaly (R3.4): robustness across data sets and plausible reasons.

Units: AR6 SAS; NWIP = north-west India + Pakistan box (23-35N, 66-78E; where the submitted text
located the significant decrease); rest of SAS. All on the ERA5 0.25-deg analysis-land cells.
For each unit (cos-lat weighted means of annual series):
  compound/drought (ERA5, CRU-P, GPCC-P, CHIRPS-P swaps; analysis A) and heat (ERA5): means in
  1950-79, 1980-95, 1996-2025 (when the decline happened), Theil-Sen trend 1979-end;
  drought P-only and PET-only counterfactual trends (what carries the drought change);
  monsoon-season (JJAS) and annual precipitation trends: ERA5, CRU, GPCC, CHIRPS;
  ET0 (FAO-56, ERA5) and CRU PET trends; irrigated-area fraction (HYDE 3.5) 1950 -> 2025;
  heat months ERA5 vs Berkeley in the box (1-deg cells of analysis H).
Output: analysis_data/south_asia/*.csv + printed digest.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import regions

DR = ROOT / "analysis_data"; C = DR / "cache"; SW = DR / "swap"
OUT = DR / "south_asia"; OUT.mkdir(exist_ok=True)
E = np.load(C / "era5_land.npz")
LA = np.repeat(E["lat"], E["lon"].size)[E["cell"]]; LO = np.tile(E["lon"], E["lat"].size)[E["cell"]]
W = np.cos(np.deg2rad(LA))
tab = regions.ar6_region_table().set_index("abbrev")
sas = E["ar6"] == tab.loc["SAS", "region_index"]
box = (LA >= 23) & (LA <= 35) & (LO >= 66) & (LO <= 78)
UNITS = {"SAS": sas, "NWIP_box": box & np.isfinite(E["ai"]), "SAS_excl_NWIP": sas & ~box}
t = pd.DatetimeIndex(E["time"])


def ts(y, x0=None, yrs=None):
    y = np.asarray(y, float)
    if x0 is not None:
        y = y[yrs >= x0]
    return pmk.sens_slope(y).slope * 10


def hr(y):
    return pmk.hamed_rao_modification_test(np.asarray(y, float)).p


rows = []
EXPS = {"ERA5": "era5_1950_2025", "CRU-P": "cruP_era5PET_1950_2025", "CRU-full": "cruP_cruPET_1950_2025",
        "GPCC-P(to2020)": "gpccP_era5PET_1950_2020", "CHIRPS-P(1981-)": "chirpsP_era5PET_1981_2025"}
heat_ann = E["heat"].reshape(76, 12, -1).sum(1).astype(float)
for u, m in UNITS.items():
    w = W * m
    # heat (ERA5, same for all swaps)
    hy = heat_ann @ w / w.sum(); yrs = np.arange(1950, 2026)
    rows.append(dict(unit=u, data="ERA5", var="heat", m_1950_79=hy[:30].mean(), m_1980_95=hy[30:46].mean(), m_1996_2025=hy[46:].mean(),
                     ts79=ts(hy, 1979, yrs), hr_p79=hr(hy[yrs >= 1979])))
    for lab, ex in EXPS.items():
        d = np.load(SW / f"{ex}_cells.npz"); yy = d["years"]; use = d["use"] & m
        ww = W * use
        if ww.sum() == 0:
            continue
        for var in ("compound", "drought"):
            y = d[var].astype(float) @ ww / ww.sum()
            s = pd.Series(y, index=yy)
            rows.append(dict(unit=u, data=lab, var=var, m_1950_79=s.loc[1950:1979].mean(), m_1980_95=s.loc[1980:1995].mean(),
                             m_1996_2025=s.loc[1996:2025].mean(), ts79=ts(y, 1979, yy), hr_p79=hr(y[yy >= 1979])))
        ser = pd.read_csv(SW / f"{ex}_series.csv", index_col=0)
st = pd.DataFrame(rows); st.to_csv(OUT / "sas_series_stats.csv", index=False)

# counterfactual drought trends need cell-level counterfactuals -> recompute for the units (ERA5, CRU-P)
sys.path.insert(0, str(ROOT / "analysis/alternative_data"))
from chd import spei as S
from scipy.special import ndtri


def cf_drought(P, PET, msk):
    Pm, Em = P[:, msk].astype(np.float64), PET[:, msk].astype(np.float64)
    D = Pm - Em; T = D.shape[0]; mm = np.arange(T) % 12
    res = {k: np.zeros(D.shape, bool) for k in ("actual", "P_only", "PET_only")}
    for k in range(12):
        i = mm == k
        xi, al, ka, l2 = S._glo_params(*S._pwm(np.sort(D[i], axis=0)))
        for key, Dx in (("actual", D[i]), ("P_only", Pm[i] - Em[i].mean(0)), ("PET_only", Pm[i].mean(0) - Em[i])):
            res[key][i] = ndtri(np.clip(S._glo_cdf(Dx, xi, al, ka), 1e-6, 1 - 1e-6)) <= -1
    return res


Pc = {"ERA5": E["P"], "CRU": np.load(C / "cru_pre_land.npz")["X"]}
PETc = {"ERA5-ET0": E["PET"], "CRU-PET": np.load(C / "cru_pet_land.npz")["X"]}
cf = []
for u, m in UNITS.items():
    w = W[m]
    for pl, pe in (("ERA5", "ERA5-ET0"), ("CRU", "ERA5-ET0"), ("CRU", "CRU-PET")):
        r = cf_drought(Pc[pl], PETc[pe], m)
        rec = dict(unit=u, P=pl, PET=pe)
        for key, v in r.items():
            y = v.reshape(76, 12, -1).sum(1) @ w / w.sum()
            rec[f"{key}_ts_full"] = ts(y); rec[f"{key}_ts79"] = ts(y, 1979, np.arange(1950, 2026))
            rec[f"{key}_change"] = y[46:].mean() - y[:30].mean()
        cf.append(rec)
cfd = pd.DataFrame(cf); cfd.to_csv(OUT / "sas_counterfactual.csv", index=False)

# precipitation (annual and JJAS) and PET trends
src = {"ERA5": (E["P"], t), "CRU": None, "GPCC": None, "CHIRPS": None}
for nm, f in (("CRU", "cru_pre"), ("GPCC", "gpcc"), ("CHIRPS", "chirps")):
    d = np.load(C / f"{f}_land.npz"); src[nm] = (d["X"], pd.DatetimeIndex(d["time"]))
pet = {"ERA5-ET0": (E["PET"], t)}
d = np.load(C / "cru_pet_land.npz"); pet["CRU-PET"] = (d["X"], pd.DatetimeIndex(d["time"]))
pr = []
for u, m in UNITS.items():
    w = W * m
    for nm, (X, tt) in list(src.items()) + list(pet.items()):
        uy = np.unique(tt.year)
        ann = np.array([np.nansum(X[tt.year == y][:, m], 0) @ W[m] / W[m].sum() for y in uy])
        jj = np.array([np.nansum(X[(tt.year == y) & tt.month.isin([6, 7, 8, 9])][:, m], 0) @ W[m] / W[m].sum() for y in uy])
        k = uy >= 1979
        pr.append(dict(unit=u, var="PET" if "PET" in nm else "P", data=nm, years=f"{uy[0]}-{uy[-1]}", mean_annual=ann.mean(),
                       ann_ts79_mm_dec=ts(ann[k]), ann_ts79_pct_dec=100 * ts(ann[k]) / ann.mean(), ann_hr_p79=hr(ann[k]),
                       jjas_ts79_mm_dec=ts(jj[k]), ann_ts_full_mm_dec=ts(ann)))
prd = pd.DataFrame(pr); prd.to_csv(OUT / "sas_precip_pet.csv", index=False)

# irrigation (HYDE 3.5): irrigated area / cell area
HY = np.load(C / "hyde35_land.npz")
cell_km2 = (6371.0 ** 2) * np.deg2rad(0.25) * np.abs(np.sin(np.deg2rad(LA + 0.125)) - np.sin(np.deg2rad(LA - 0.125)))
irr = []
for u, m in UNITS.items():
    for y in (1950, 1970, 1990, 2010, 2025):
        i = int(np.flatnonzero(HY["years"] == y)[0])
        irr.append(dict(unit=u, year=y, irrigated_frac=float(HY["irrigated"][i, m].sum() / cell_km2[m].sum()),
                        cropland_frac=float(HY["cropland"][i, m].sum() / cell_km2[m].sum()),
                        pop_M=float(HY["pop"][i, m].sum() / 1e6)))
irr = pd.DataFrame(irr); irr.to_csv(OUT / "sas_irrigation.csv", index=False)

# heat months: ERA5 vs Berkeley on 1-deg cells inside the box / SAS (analysis H)
H = np.load(DR / "obs1deg/heat.npz"); Dd = np.load(DR / "obs1deg/drought.npz")
hm = pd.DatetimeIndex(H["months"]); hyrs = np.unique(hm.year)
inbox = (H["lat"] >= 23) & (H["lat"] <= 35) & (H["lon"] >= 66) & (H["lon"] <= 78)
insas = Dd["ar6"] == tab.loc["SAS", "region_index"]
hb = []
for u, m in (("SAS(1deg kept)", insas), ("NWIP_box(1deg)", inbox)):
    w = np.cos(np.deg2rad(H["lat"][m]))
    for lab, F in (("ERA5", H["hw_e5"]), ("Berkeley", H["hw_be"])):
        A = np.stack([F[hm.year == y][:, m].sum(0) for y in hyrs]).astype(float) @ w / w.sum()
        hb.append(dict(unit=u, data=lab, n_cells=int(m.sum()), m_1951_79=A[:29].mean(), m_1996_2023=A[-28:].mean(),
                       ts79=ts(A, 1979, hyrs), ts_full=ts(A)))
hb = pd.DataFrame(hb); hb.to_csv(OUT / "sas_heat_era5_vs_berkeley.csv", index=False)

pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_rows", 200)
for nm, df in (("series stats", st), ("drought counterfactuals (actual / P-only / PET-only)", cfd),
               ("precipitation and PET", prd), ("irrigation (HYDE 3.5)", irr), ("heat months ERA5 vs Berkeley", hb)):
    print(f"\n=== {nm}\n", df.to_string(index=False))
