"""D step 2: exposure with annually varying HYDE 3.5 population/cropland (R3.1, R3.2, R1 two stories).

Hazard h_c(t) = annual compound months per land cell from the swap experiments
(analysis_data/swap/<exp>_cells.npz; era5_1950_2025 == submitted). Population p_c(t) from HYDE 3.5
(dynamic), HYDE fixed at 2025, or LandScan 2024 fixed (submitted weighting).

Per window [y0, y1] with early/late = first/last `nper` years:
  per-person frequency f(t) = sum p h / sum p   (event-months per person per year)
  total exposure       E(t) = sum p h          (person-months per year)
  decomposition of E_late - E_early from cell period means (Jones et al. 2015 style):
      hazard term sum P0 dH, population term sum H0 dP, interaction sum dP dH
  by aridity class and AR6 region (incl. Africa share of the net exposure change),
  urban vs rural (HYDE), cropland (HYDE cropland/irrigated/rainfed km2-weighted frequency and
  cropland exposure in km2-months).
Output: analysis_data/exposure/*.csv and a printed digest.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pymannkendall as pmk
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import regions, drylands

CACHE, SW = ROOT / "analysis_data" / "cache", ROOT / "analysis_data" / "swap"
OUT = ROOT / "analysis_data" / "exposure"; OUT.mkdir(exist_ok=True)
E = np.load(CACHE / "era5_land.npz")
cell, ai, ar6 = E["cell"], E["ai"], E["ar6"]
HY = np.load(CACHE / "hyde35_land.npz")
HYR = HY["years"]
ls = xr.open_dataset(ROOT / "data_aux" / "population_landscan_2024.nc")["pop"].values.ravel()[cell]
TAB = regions.ar6_region_table()
AB = dict(zip(TAB.region_index, TAB.abbrev))
AFRICA = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
CLASSES = {lab: (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
           for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
CLASSES["drylands"] = ai < 0.65


def ts(y, x):
    return pmk.sens_slope(np.asarray(y, float)).slope * 10


def hrp(y):
    return pmk.hamed_rao_modification_test(np.asarray(y, float)).p


def hazard(exp):
    d = np.load(SW / f"{exp}_cells.npz")
    h = d["compound"].astype(np.float32)
    h[:, ~d["use"]] = np.nan
    return h, d["years"]


def pop_layer(kind, yrs, var="pop"):
    if kind == "hyde_dynamic":
        return HY[var][np.searchsorted(HYR, yrs)]
    if kind == "hyde_2025":
        return np.repeat(HY[var][-1:], len(yrs), 0)
    if kind == "landscan_2024":
        return np.repeat(ls[None].astype(np.float32), len(yrs), 0)
    raise ValueError(kind)


def analyse(exp, y0, y1, nper=30, tag=None):
    h, hy = hazard(exp)
    k = (hy >= y0) & (hy <= y1)
    h, yrs = h[k], hy[k]
    ok = np.isfinite(h).all(0)
    h = np.where(ok, h, 0.0)
    e_idx, l_idx = slice(0, nper), slice(len(yrs) - nper, len(yrs))
    rows, series = [], {}
    for pk in ("hyde_dynamic", "hyde_2025", "landscan_2024"):
        P = pop_layer(pk, yrs) * ok
        f = (P * h).sum(1) / P.sum(1)
        Et = (P * h).sum(1)
        series[f"perperson|{pk}"] = f
        series[f"exposure_bn|{pk}"] = Et / 1e9
        H0, H1 = h[e_idx].mean(0), h[l_idx].mean(0)
        P0, P1 = P[e_idx].mean(0), P[l_idx].mean(0)
        dE = (P1 * H1).sum() - (P0 * H0).sum()
        hz, pt, ix = (P0 * (H1 - H0)).sum(), (H0 * (P1 - P0)).sum(), ((P1 - P0) * (H1 - H0)).sum()
        kk = yrs >= 1979
        rec = dict(exp=exp, window=f"{y0}-{y1}", pop=pk, f_early=f[e_idx].mean(), f_late=f[l_idx].mean(),
                   f_pct=100 * (f[l_idx].mean() / f[e_idx].mean() - 1),
                   f_ts_1979=ts(f[kk], yrs[kk]), f_hr_p_1979=hrp(f[kk]), f_ts_full=ts(f, yrs),
                   E_early_bn=(P0 * H0).sum() / 1e9, E_late_bn=(P1 * H1).sum() / 1e9,
                   dE_bn=dE / 1e9, share_hazard=hz / dE, share_population=pt / dE, share_interaction=ix / dE)
        # Africa / regions share of the net exposure change, and region per-person trends
        dEc = P1 * H1 - P0 * H0
        for ab in AFRICA:
            pass
        afr = np.isin(ar6, [i for i, a in AB.items() if a in AFRICA])
        rec["africa_pop_share_late"] = P1[afr].sum() / P1.sum()
        rec["africa_dE_share"] = dEc[afr].sum() / dE
        for cl, m in CLASSES.items():
            rec[f"{cl}_pop_share_late"] = P1[m].sum() / P1.sum()
            rec[f"{cl}_dE_share"] = dEc[m].sum() / dE
            fc = (P[:, m] * h[:, m]).sum(1) / P[:, m].sum(1)
            rec[f"{cl}_f_ts_1979"] = ts(fc[kk], yrs[kk])
            rec[f"{cl}_f_pct"] = 100 * (fc[l_idx].mean() / fc[e_idx].mean() - 1)
            series[f"perperson_{cl}|{pk}"] = fc
        rows.append(rec)
        if pk == "hyde_dynamic":
            reg = []
            for ri, ab in AB.items():
                m = ar6 == ri
                if P1[m].sum() == 0:
                    continue
                fr = (P[:, m] * h[:, m]).sum(1) / np.maximum(P[:, m].sum(1), 1)
                reg.append(dict(region=ab, pop_late_M=P1[m].sum() / 1e6, pop_share_late=P1[m].sum() / P1.sum(),
                                dE_share=dEc[m].sum() / dE, f_ts_1979=ts(fr[kk], yrs[kk]),
                                f_hr_p_1979=hrp(fr[kk]) if kk.sum() > 10 else np.nan,
                                f_pct=100 * (fr[l_idx].mean() / max(fr[e_idx].mean(), 1e-9) - 1)))
            pd.DataFrame(reg).to_csv(OUT / f"regions_{tag or exp}.csv", index=False)
            # urban / rural (HYDE definitions) and cropland
            for var in ("pop_urban", "pop_rural"):
                Pu = pop_layer("hyde_dynamic", yrs, var) * ok
                fu = (Pu * h).sum(1) / Pu.sum(1)
                rec[f"{var}_f_ts_1979"] = ts(fu[kk], yrs[kk])
                rec[f"{var}_f_pct"] = 100 * (fu[l_idx].mean() / fu[e_idx].mean() - 1)
            for var in ("cropland", "irrigated", "rainfed"):
                C = pop_layer("hyde_dynamic", yrs, var) * ok
                fcr = (C * h).sum(1) / C.sum(1)
                series[f"cropfreq_{var}"] = fcr
                rec[f"{var}_f_ts_1979"] = ts(fcr[kk], yrs[kk])
                rec[f"{var}_f_pct"] = 100 * (fcr[l_idx].mean() / fcr[e_idx].mean() - 1)
                rec[f"{var}_exposure_Mkm2mo_early"] = (C[e_idx] * h[e_idx]).sum(1).mean() / 1e6
                rec[f"{var}_exposure_Mkm2mo_late"] = (C[l_idx] * h[l_idx]).sum(1).mean() / 1e6
    pd.DataFrame(series, index=yrs).to_csv(OUT / f"series_{tag or exp}.csv")
    return rows


RUNS = [("era5_1950_2025", 1950, 2025, 30, None),
        ("cruP_era5PET_1950_2025", 1950, 2025, 30, None),
        ("gpccP_era5PET_1950_2020", 1950, 2020, 30, None),
        ("era5_1950_2020", 1950, 2020, 30, None),
        # common window for all four precipitation sources (CHIRPS starts 1981), decade end-points
        ("era5_1981_2025_chirpsmask", 1981, 2025, 15, "era5_1981_2025_chirpsmask"),
        ("chirpsP_era5PET_1981_2025", 1981, 2025, 15, None),
        ("cruP_era5PET_1981_2025", 1981, 2025, 15, None),
        ("era5_1981_2025", 1981, 2025, 15, None)]

if __name__ == "__main__":
    allrows = []
    for exp, y0, y1, nper, tag in RUNS:
        if (SW / f"{exp}_cells.npz").exists():
            allrows += analyse(exp, y0, y1, nper, tag)
            print("done", exp, flush=True)
    df = pd.DataFrame(allrows)
    df.to_csv(OUT / "exposure_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_columns", 40)
    core = ["exp", "window", "pop", "f_early", "f_late", "f_pct", "f_ts_1979", "f_hr_p_1979", "f_ts_full",
            "E_early_bn", "E_late_bn", "share_hazard", "share_population", "share_interaction",
            "africa_pop_share_late", "africa_dE_share"]
    print(df[core].to_string(index=False))
    cls = ["exp", "pop"] + [f"{c}_{s}" for c in ["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands"]
                            for s in ("pop_share_late", "dE_share", "f_ts_1979")]
    print(df[df["pop"] == "hyde_dynamic"][cls].T.to_string())
    extra = [c for c in df.columns if c.startswith(("pop_urban", "pop_rural", "cropland", "irrigated", "rainfed"))]
    print(df[df["pop"] == "hyde_dynamic"][["exp"] + extra].T.to_string())
