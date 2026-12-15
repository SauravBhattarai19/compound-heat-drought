"""S: the revised numbers for every unit the paper reports, with ONE metric policy (audit item 7; R1.6
"linear fits on non-linear data", E.1 accurate reporting, R3.6 numbers to SI tables).

Metric policy (decided by B/shape_models: the full record is non-linear, residual rho ~ 0.75):
  PRIMARY    period change, mean(1996-2025) - mean(1950-1979), with an effective-n 95% CI and p
             (robust_stats.period_diff), and the relative change;
  SECONDARY  OLS trend 1979-2025 (Reviewer 1's recommendation, R1.5; 2026-12-02) with the AR(1)-adjusted
             standard error and Student t (robust_stats.ols_trend): columns tr79, tr79_lo, tr79_hi, p79;
             ts79_ref = Theil-Sen slope over 1979-2025, kept only for the OLS-vs-Theil-Sen comparison;
  REFERENCE  OLS trend 1950-1978 (trpre, p_pre; supports "declined slightly before the late 1970s").
  No full-record (1950-2025) straight-line rate is reported any more (R1.6).
Units: land, aridity classes, drylands, humid, the 44 AR6 regions, the 15 named-desert patches (submitted
masks, figures/manuscript/nature/cache/fields.nc `patch`), and person-weighted (HYDE 3.5 annual population)
and cropland-weighted (HYDE 3.5 annual cropland) land, drylands, humid and Africa.
Tables (analysis_data/paper_numbers/):
  S1_units_era5.csv            ERA5, submitted definition, compound / heat / drought, all metrics
  S2_units_across_W1.csv       compound and drought change and 1979-2020 trend on the common window and
                               cells of M (ERA5, CRU-P, CRU-full, GPCC-P, ERA5-pev) + agreement summary
  S3_units_across_W2.csv       the same on W2 (1983-2020, 60S-60N; + CHIRPS-P; Africa + TAMSAT-P)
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

DR = ROOT / "analysis_data"; OUT = DR / "paper_numbers"; OUT.mkdir(exist_ok=True)
E = np.load(DR / "cache/era5_land.npz"); cell, ai, ar6 = E["cell"], E["ai"], E["ar6"]
lat2 = np.repeat(E["lat"], E["lon"].size)[cell]; W = np.cos(np.deg2rad(lat2))
patch = xr.open_dataset(ROOT / "figures/manuscript/nature/cache/fields.nc")["patch"].values.ravel()[cell]
pj = pd.read_json(ROOT / "figures/manuscript/nature/cache/patches.json").set_index("id")
HY = np.load(DR / "cache/hyde35_land.npz")
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev)); NAMES = dict(zip(TAB.abbrev, TAB.name))
AFR = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
afr = np.isin(ar6, [i for i, a in AB.items() if a in AFR])


def units():
    U = {("aggregate", "land"): np.ones(ai.size, bool)}
    for i, lab in enumerate(drylands.AI_CLASS_LABELS):
        U[("aridity", lab)] = (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
    U[("aridity", "drylands (AI<0.65)")] = ai < 0.65
    for ri, ab in AB.items():
        if (ar6 == ri).sum() >= 50:
            U[("AR6", ab)] = ar6 == ri
    for pid, r in pj.iterrows():
        U[("desert", r["name"])] = patch == pid
    return U


U = units()
WEIGHTED = {"person-weighted": "pop", "cropland-weighted": "cropland"}
WUNITS = {"land": np.ones(ai.size, bool), "drylands (AI<0.65)": ai < 0.65, "humid": ai >= 0.65, "Africa": afr}


def unit_series(Aa, m, wt=None, yrs=None):
    if wt is None:
        w = W * m; return Aa @ w / w.sum()
    Wt = wt[np.searchsorted(HY["years"], yrs)] * m
    return (Aa * Wt).sum(1) / Wt.sum(1)


def metrics(y, yrs, early, late):
    pdif = RS.period_diff(y, yrs, early, late)
    r = dict(mean=float(y.mean()), early=pdif["early_mean"], late=pdif["late_mean"], change=pdif["diff"],
             change_lo=pdif["diff_lo"], change_hi=pdif["diff_hi"], pct=pdif["pct"], p_change=pdif["p_diff"])
    k = yrs >= 1979
    o = RS.ols_trend(y[k])
    r.update(tr79=o["slope"] * 10, tr79_lo=o["lo"] * 10, tr79_hi=o["hi"] * 10, p79=o["p"], phi79=o["phi_bc"],
             ts79_ref=RS.theil_sen(y[k]) * 10)
    kp = yrs <= 1978
    if kp.sum() >= 20:
        o = RS.ols_trend(y[kp]); r.update(trpre=o["slope"] * 10, p_pre=o["p"])
    return r


# ---- S1: ERA5 --------------------------------------------------------------------------------------------------
c = np.load(DR / "swap/era5_1950_2025_cells.npz"); yrs = c["years"]
ANN = {"compound": c["compound"].astype(np.float64), "drought": c["drought"].astype(np.float64),
       "heat": E["heat"].reshape(76, 12, -1).sum(1).astype(np.float64)}
rows = []
for (kind, name), m in U.items():
    for var, Aa in ANN.items():
        y = unit_series(Aa, m)
        rows.append(dict(kind=kind, unit=name, full_name=NAMES.get(name, name), var=var, n_cells=int(m.sum()),
                         **metrics(y, yrs, (1950, 1979), (1996, 2025))))
for wlab, wkey in WEIGHTED.items():
    for name, m in WUNITS.items():
        for var, Aa in ANN.items():
            y = unit_series(Aa, m, HY[wkey], yrs)
            rows.append(dict(kind=wlab, unit=name, full_name=name, var=var, n_cells=int(m.sum()), **metrics(y, yrs, (1950, 1979), (1996, 2025))))
S1 = pd.DataFrame(rows); S1.to_csv(OUT / "S1_units_era5.csv", index=False)
print("S1 written", len(S1), flush=True)


# ---- S2 / S3: across data sets on the common windows ---------------------------------------------------------
def across(wname, early, late, sets):
    C = np.load(DR / f"same_window/cells_{wname}.npz"); yy = C["years"]
    out = []
    for cells_lab, base in sets(C):
        for (kind, name), m in list(U.items()) + [(("person-weighted", k), v) for k, v in WUNITS.items()]:
            mm = m & base
            if mm.sum() < 50:
                continue
            for var in ("compound", "drought"):
                labs = [k.split("|")[0] for k in C.files if k.endswith(f"|{var}|actual")]
                for lab in labs:
                    Aa = C[f"{lab}|{var}|actual"].astype(np.float64)
                    if cells_lab == "common" and lab == "TAMSAT-P":
                        continue
                    y = unit_series(Aa, mm, HY["pop"], yy) if kind == "person-weighted" else unit_series(Aa, mm)
                    if np.std(y) == 0:
                        continue
                    pdif = RS.period_diff(y, yy, early, late); k = yy >= 1979
                    o = RS.ols_trend(y[k])
                    out.append(dict(window=wname, cells=cells_lab, kind=kind, unit=name, var=var, data=lab, n_cells=int(mm.sum()),
                                    early=pdif["early_mean"], late=pdif["late_mean"], change=pdif["diff"], pct=pdif["pct"],
                                    p_change=pdif["p_diff"], tr79=o["slope"] * 10, p79=o["p"]))
    df = pd.DataFrame(out)
    g = df.groupby(["window", "cells", "kind", "unit", "var"])
    summ = g.apply(lambda s: pd.Series(dict(n_data=len(s), n_sig_increase_change=int(((s.change > 0) & (s.p_change < 0.05)).sum()),
                                            n_sig_decrease_change=int(((s.change < 0) & (s.p_change < 0.05)).sum()),
                                            pct_min=s.pct.min(), pct_max=s.pct.max(), tr79_min=s.tr79.min(), tr79_max=s.tr79.max(),
                                            n_sig_increase_tr79=int(((s.tr79 > 0) & (s.p79 < 0.05)).sum()),
                                            era5_pct=float(s.loc[s.data == "ERA5", "pct"].iloc[0]) if (s.data == "ERA5").any() else np.nan)),
                   include_groups=False).reset_index()
    return df, summ


W1sets = lambda C: [("common", C["common"])]
W2sets = lambda C: [("common", C["common"]), ("tamsat", C["tamsat_common"])]
d2, s2 = across("W1_1951_2020", (1951, 1980), (1991, 2020), W1sets)
d2.to_csv(OUT / "S2_units_across_W1.csv", index=False); s2.to_csv(OUT / "S2_units_across_W1_summary.csv", index=False)
print("S2 written", flush=True)
if (DR / "same_window/cells_W2_1983_2020.npz").exists():
    d3, s3 = across("W2_1983_2020", (1983, 2001), (2002, 2020), W2sets)
    d3.to_csv(OUT / "S3_units_across_W2.csv", index=False); s3.to_csv(OUT / "S3_units_across_W2_summary.csv", index=False)
    print("S3 written", flush=True)
# ---- digest ---------------------------------------------------------------------------------------------------------
pd.set_option("display.width", 260, "display.float_format", "{:.3f}".format, "display.max_rows", 400)
k = S1[(S1["var"] == "compound") & S1.kind.isin(["aggregate", "aridity", "person-weighted", "cropland-weighted"])]
print(k[["kind", "unit", "mean", "early", "late", "change", "change_lo", "change_hi", "pct", "p_change", "tr79", "p79", "ts79_ref", "trpre", "p_pre"]].to_string(index=False))
r = S1[(S1["var"] == "compound") & (S1.kind == "AR6")].sort_values("change", ascending=False)
print(r[["unit", "mean", "early", "late", "change", "p_change", "tr79", "p79"]].head(12).to_string(index=False))
print(s2[(s2["var"] == "compound") & s2.kind.isin(["aggregate", "aridity", "person-weighted"])].to_string(index=False))
