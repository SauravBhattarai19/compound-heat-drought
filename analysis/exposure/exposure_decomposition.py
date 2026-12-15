"""D step 4 (audit item 6; R1.1 "two stories", R3.2 hazard vs exposure, Africa claim): what drives the
exposure rise in each unit -- hazard or population?

For every unit (global land, aridity classes, drylands, humid, Africa = the eight African AR6 regions
(Mediterranean North Africa is in AR6 MED), African drylands / humid, each AR6 region) and hazard data set:
  dE = sum(P1 H1) - sum(P0 H0)  (period means; P = HYDE 3.5 annual population, H = annual compound months)
  shares of dE: hazard sum(P0 dH), population sum(H0 dP), interaction sum(dP dH)   (Jones et al. 2015)
  symmetric (Shapley) split, no interaction term: hazard sum(dH (P0+P1)/2), population sum(dP (H0+H1)/2)
  share of the GLOBAL dE, population share (late period), population growth factor P1/P0,
  hazard change at fixed early population: sum(P0 H1)/sum(P0 H0) - 1   (what the average resident of 1950-79
      would have seen; isolates the hazard from where people moved/grew),
  per-person frequency change with dynamic population, and the per-person trend since 1979 (Theil-Sen,
      AR(1)-model p).
Runs: full record (ERA5, CRU-P 1950-2025; GPCC-P, ERA5 1950-2020; 30-yr periods), satellite era
(ERA5 on CHIRPS cells, CHIRPS-P 1981-2025; 15-yr periods), Africa on TAMSAT cells (TAMSAT, CHIRPS, CRU-P,
ERA5 1983-2025; GPCC, ERA5 1983-2020; 15-yr periods).
Output: analysis_data/exposure/decomposition_by_unit.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis/statistics"))
from chd import regions, drylands
import robust_stats as RS

DR = ROOT / "analysis_data"
E = np.load(DR / "cache/era5_land.npz"); ai, ar6 = E["ai"], E["ar6"]
HY = np.load(DR / "cache/hyde35_land.npz")
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev))
AFR = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
afr = np.isin(ar6, [i for i, a in AB.items() if a in AFR])
UNITS = {"global": np.ones(ai.size, bool)}
for i, lab in enumerate(drylands.AI_CLASS_LABELS):
    UNITS[lab] = (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
UNITS.update({"drylands": ai < 0.65, "humid (AI>=0.65)": ai >= 0.65, "Africa": afr, "Africa drylands": afr & (ai < 0.65),
              "Africa humid": afr & (ai >= 0.65), "non-Africa": ~afr})
for ri, ab in AB.items():
    if (ar6 == ri).any():
        UNITS[f"AR6:{ab}"] = ar6 == ri
RUNS = [("era5_1950_2025", 1950, 2025, 30, "full"), ("cruP_era5PET_1950_2025", 1950, 2025, 30, "full"),
        ("gpccP_era5PET_1950_2020", 1950, 2020, 30, "full"), ("era5_1950_2020", 1950, 2020, 30, "full"),
        ("era5_1981_2025_chirpsmask", 1981, 2025, 15, "satellite"), ("chirpsP_era5PET_1981_2025", 1981, 2025, 15, "satellite"),
        ("tamsatP_era5PET_1983_2025", 1983, 2025, 15, "africa_tamsat"), ("chirpsP_era5PET_1983_2025_tamsatmask", 1983, 2025, 15, "africa_tamsat"),
        ("cruP_era5PET_1983_2025_tamsatmask", 1983, 2025, 15, "africa_tamsat"), ("era5_1983_2025_tamsatmask", 1983, 2025, 15, "africa_tamsat"),
        ("gpccP_era5PET_1983_2020_tamsatmask", 1983, 2020, 15, "africa_tamsat"), ("era5_1983_2020_tamsatmask", 1983, 2020, 15, "africa_tamsat")]
rows = []
for exp, y0, y1, nper, kind in RUNS:
    d = np.load(DR / f"swap/{exp}_cells.npz"); yy = d["years"]; k = (yy >= y0) & (yy <= y1)
    use = d["use"]; h = np.where(use, d["compound"][k].astype(float), 0); yy = yy[k]
    P = HY["pop"][np.searchsorted(HY["years"], yy)] * use
    e, l = slice(0, nper), slice(len(yy) - nper, len(yy))
    H0, H1, P0, P1 = h[e].mean(0), h[l].mean(0), P[e].mean(0), P[l].mean(0)
    dEc = P1 * H1 - P0 * H0; dEg = dEc.sum()
    k79 = yy >= 1979
    for u, m in UNITS.items():
        m = m & use
        if kind == "africa_tamsat" and not u.startswith(("Africa", "AR6:")):
            continue
        if P1[m].sum() < 1e6:
            continue
        dE = dEc[m].sum()
        f = (P[:, m] * h[:, m]).sum(1) / P[:, m].sum(1)
        tr = RS.trend_tests(f[k79], bb=False) if k79.sum() > 20 else {"ts": np.nan, "p_trend": np.nan}
        rows.append(dict(run=exp, kind=kind, periods=f"{yy[0]}-{yy[nper - 1]} vs {yy[-nper]}-{yy[-1]}", unit=u,
                         pop_late_M=P1[m].sum() / 1e6, pop_share_late=P1[m].sum() / P1.sum(), pop_growth_x=P1[m].sum() / P0[m].sum(),
                         dE_share_of_global=dE / dEg, E_early_M=(P0 * H0)[m].sum() / 1e6, E_late_M=(P1 * H1)[m].sum() / 1e6,
                         hazard=(P0 * (H1 - H0))[m].sum() / dE, population=(H0 * (P1 - P0))[m].sum() / dE,
                         interaction=((P1 - P0) * (H1 - H0))[m].sum() / dE,
                         hazard_sym=((H1 - H0) * (P0 + P1) / 2)[m].sum() / dE, population_sym=((P1 - P0) * (H0 + H1) / 2)[m].sum() / dE,
                         hazard_change_fixedpop_pct=100 * ((P0 * H1)[m].sum() / (P0 * H0)[m].sum() - 1),
                         perperson_change_pct=100 * (f[l].mean() / f[e].mean() - 1), perperson_ts79=tr["ts"] * 10, perperson_p79=tr["p_trend"]))
    print("done", exp, flush=True)
df = pd.DataFrame(rows)
df.to_csv(DR / "exposure/decomposition_by_unit.csv", index=False)
pd.set_option("display.width", 260, "display.float_format", "{:.3f}".format, "display.max_rows", 300)
sel = ["global", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands", "humid (AI>=0.65)", "Africa", "Africa drylands", "Africa humid", "AR6:SAS", "AR6:EAS"]
cols = ["run", "unit", "pop_share_late", "pop_growth_x", "dE_share_of_global", "hazard", "population", "interaction", "hazard_sym",
        "hazard_change_fixedpop_pct", "perperson_change_pct", "perperson_ts79", "perperson_p79"]
print(df[df.unit.isin(sel)][cols].to_string(index=False))
