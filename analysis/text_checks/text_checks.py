"""T: numbers the conservatively revised main text needs that no earlier analysis wrote (2026-12-01).

The R1 text is now revised by editing the submitted sentences in place, so a few submitted statements need
their numbers recomputed under the revision's methods (AR(1)+FDR per-pixel tests, HYDE 3.5, period change):
  (a) share of cropland (HYDE 3.5 cropland fraction >= 0.01 in 1996-2025, area-weighted by cropland km2 and by
      cell area) with a significant compound increase / decrease, and where the decreases are (AR6 regions);
  (b) share of the 2025 HYDE population living where the per-pixel compound increase / decrease is significant;
  (c) named-desert patches: period change vs the change of their host AR6 region (submitted: "eight above,
      seven below" for trends);
  (d) Supplementary Table 'aridityrobust' rebuilt on the period change: aridity classes from AI 1950-2025 (main),
      AI 1950-1979, AI 1961-1990, and the independent Koppen-Geiger classes (desert BW, steppe BS, other);
      share of land keeping its class.
Inputs: analysis_data/cache/{era5_land,hyde35_land}.npz, swap/era5_1950_2025_cells.npz (annual compound and drought
counts, reproduce the submitted series), pixel_significance/pixel_tests_era5.npz, data_aux/koppen_desert_mask.nc,
the submitted desert patches (figures/manuscript/nature/cache/fields.nc).
Outputs: analysis_data/text_checks/{cropland_pop_sig.csv, desert_vs_host.csv, aridity_robust.csv}; stdout summary.
Run from the repo root: python3 analysis/text_checks/text_checks.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(A / "statistics"))
import robust_stats as RS
from chd import regions, drylands

DR = ROOT / "analysis_data"; OUT = DR / "text_checks"; OUT.mkdir(exist_ok=True)
E = np.load(DR / "cache/era5_land.npz"); cell, ai, ar6 = E["cell"], E["ai"], E["ar6"]
nlon = E["lon"].size
lat_c = E["lat"][cell // nlon]
W = np.cos(np.deg2rad(lat_c))                                  # area weight (proportional)
R = 6371.0088; d = np.deg2rad(0.25)
cell_km2 = R**2 * d * (np.sin(np.deg2rad(np.minimum(lat_c + 0.125, 90))) - np.sin(np.deg2rad(np.maximum(lat_c - 0.125, -90))))
HY = np.load(DR / "cache/hyde35_land.npz"); hy_years = HY["years"]
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev))
PX = np.load(DR / "pixel_significance/pixel_tests_era5.npz")
assert np.array_equal(PX["cell"], cell)
sig = PX["compound_1950-2025_sigfdr"]; z = PX["compound_1950-2025_z"]
inc, dec = sig & (z > 0), sig & (z < 0)

# ---- (a) cropland ---------------------------------------------------------------------------------------------
late = (hy_years >= 1996) & (hy_years <= 2025)
crop_km2 = HY["cropland"][late].mean(0)
crop_frac = crop_km2 / cell_km2
cm = crop_frac >= 0.01
rows = []
for lab, w in (("cropland, cell-area weighted (frac>=0.01)", W * cm), ("cropland km2 weighted", crop_km2)):
    rows.append(dict(what=lab, inc=float((w * inc).sum() / w.sum()), dec=float((w * dec).sum() / w.sum())))
dec_w = crop_km2 * dec
by = pd.Series(dec_w).groupby(ar6).sum() / dec_w.sum()
by.index = [AB.get(i, str(i)) for i in by.index]
dec_regions = by.sort_values(ascending=False).head(6)

# ---- (b) population 2025 --------------------------------------------------------------------------------------
pop25 = HY["pop"][np.searchsorted(hy_years, 2025)]
rows.append(dict(what="HYDE 2025 population", inc=float((pop25 * inc).sum() / pop25.sum()),
                 dec=float((pop25 * dec).sum() / pop25.sum()), total_bn=float(pop25.sum() / 1e9)))
pd.DataFrame(rows).to_csv(OUT / "cropland_pop_sig.csv", index=False)
print("(a,b) significance shares (AR(1)+FDR, compound 1950-2025):")
print(pd.DataFrame(rows).to_string(index=False))
print("   cropland km2 with a significant decrease, by AR6 region:", (dec_regions * 100).round(0).to_dict())

# ---- annual series --------------------------------------------------------------------------------------------
c = np.load(DR / "swap/era5_1950_2025_cells.npz"); yrs = c["years"]
ANN = {"compound": c["compound"].astype(np.float64), "drought": c["drought"].astype(np.float64),
       "heat": E["heat"].reshape(76, 12, -1).sum(1).astype(np.float64)}


def series(Aa, m):
    w = W * m
    return Aa @ w / w.sum()


def met(y):
    p = RS.period_diff(y, yrs, (1950, 1979), (1996, 2025)); k = yrs >= 1979
    o = RS.ols_trend(y[k])                                   # OLS, AR(1)-adjusted t (2026-12-02, R1.5)
    return dict(early=p["early_mean"], late=p["late_mean"], change=p["diff"], lo=p["diff_lo"], hi=p["diff_hi"],
                pct=p["pct"], p_change=p["p_diff"], tr79=o["slope"] * 10, p79=o["p"])


# ---- (c) desert patches vs host region ------------------------------------------------------------------------
patch = xr.open_dataset(ROOT / "figures/manuscript/nature/cache/fields.nc")["patch"].values.ravel()[cell]
pj = pd.read_json(ROOT / "figures/manuscript/nature/cache/patches.json").set_index("id")
rows = []
for pid, r in pj.iterrows():
    m = patch == pid
    host = pd.Series(ar6[m]).mode().iloc[0]
    mp, mh = met(series(ANN["compound"], m)), met(series(ANN["compound"], ar6 == host))
    rows.append(dict(desert=r["name"], host=AB[host], patch_change=mp["change"], p_patch=mp["p_change"],
                     host_change=mh["change"], above=mp["change"] > mh["change"]))
dv = pd.DataFrame(rows); dv.to_csv(OUT / "desert_vs_host.csv", index=False)
print("\n(c) desert patch change vs host region:")
print(dv.round(3).to_string(index=False))
print("   above host:", int(dv.above.sum()), " below:", int((~dv.above).sum()))

# ---- (d) aridity classes under alternative definitions ---------------------------------------------------------
P, PET, t = E["P"], E["PET"], pd.DatetimeIndex(E["time"])


def ai_period(y0, y1):
    k = (t.year >= y0) & (t.year <= y1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return P[k].sum(0, dtype=np.float64) / PET[k].sum(0, dtype=np.float64)


def classes(a):
    return np.digitize(a, drylands.AI_CLASS_EDGES[1:-1])          # 0 hyper-arid .. 4 humid


kg = xr.open_dataset(ROOT / "data_aux/koppen_desert_mask.nc")
desert = kg["desert"].values.ravel()[cell]; steppe = kg["steppe"].values.ravel()[cell]
cls_main = classes(ai)
defs = {"AI 1950-2025 (main text)": cls_main, "AI 1950-1979": classes(ai_period(1950, 1979)),
        "AI 1961-1990": classes(ai_period(1961, 1990))}
rows = []
for dname, cl in defs.items():
    keep = float((W * (cl == cls_main)).sum() / W.sum())
    units = [(lab, cl == i) for i, lab in enumerate(drylands.AI_CLASS_LABELS)] + [("drylands (AI<0.65)", cl <= 3)]
    for lab, m in units:
        r = dict(definition=dname, cls=lab, land_pct=float(100 * (W * m).sum() / W.sum()), keep_class=keep)
        for var in ("compound", "heat", "drought"):
            mm = met(series(ANN[var], m))
            r.update({f"{var}_{k}": v for k, v in mm.items()})
        rows.append(r)
for lab, m in (("desert (BW)", desert), ("steppe (BS)", steppe), ("other climates", ~(desert | steppe))):
    r = dict(definition="Koppen-Geiger", cls=lab, land_pct=float(100 * (W * m).sum() / W.sum()), keep_class=np.nan)
    for var in ("compound", "heat", "drought"):
        mm = met(series(ANN[var], m))
        r.update({f"{var}_{k}": v for k, v in mm.items()})
    rows.append(r)
ar = pd.DataFrame(rows); ar.to_csv(OUT / "aridity_robust.csv", index=False)
print("\n(d) aridity robustness (period change 1996-2025 minus 1950-1979; trend 1979-2025 per decade):")
cols = ["definition", "cls", "land_pct", "keep_class", "compound_change", "compound_pct", "compound_p_change",
        "compound_tr79", "heat_change", "drought_change", "drought_p_change"]
print(ar[cols].round(3).to_string(index=False))
main = ar[ar.definition.str.startswith("AI 1950-2025")].set_index("cls")["compound_change"]
for dname in ("AI 1950-1979", "AI 1961-1990"):
    alt = ar[ar.definition == dname].set_index("cls")["compound_change"]
    print(f"   max |class change - main| for {dname}: {np.abs(alt - main).max():.3f}; "
          f"order preserved: {list(alt.iloc[:5].rank()) == list(main.iloc[:5].rank())}")
