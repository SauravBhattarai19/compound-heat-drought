"""H step 3: factorial comparison on identical 1-deg cells and years.
heat  in {e5 (ERA5), be (Berkeley Earth)}  x  drought in {e5, cru (CRU P & PET), gpcc_cruPET}
'be x cru' and 'be x gpcc_cruPET' contain no ERA5 input. 'e5 x e5' is the submitted definition at 1 deg.
Reports per combination: land-mean (cos-lat, common valid cells) early/late means and % change,
Theil-Sen trend 1979-end and full window (+ Hamed-Rao p), aridity-class trends and hyper-arid/humid
ratio, acceleration tests (quadratic AR(1), sup-F with linear+AR(1) bootstrap), and for heat alone
ERA5-vs-Berkeley agreement. Output: analysis_data/obs1deg/*.csv + printed digest.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE.parent / "record_shape"))
from chd import drylands, regions
from trend_acceleration_tests import sup_f, ar1_fit, ar1_noise, glsar
from statsmodels.regression.linear_model import OLS

OUT = ROOT / "analysis_data" / "obs1deg"
H = np.load(OUT / "heat.npz"); Dd = np.load(OUT / "drought.npz")
hm = pd.DatetimeIndex(H["months"])
w = np.cos(np.deg2rad(H["lat"]))
ai, ar6 = Dd["ai"], Dd["ar6"]
CL = {lab: (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
      for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
CL["drylands"] = ai < 0.65
CL["land"] = np.isfinite(ai)
AB = dict(zip(regions.ar6_region_table().region_index, regions.ar6_region_table().abbrev))
REGS = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "SAS", "EAS", "MED", "WNA", "CNA", "NAU", "SAU", "SAM", "ARP", "WCA"]
for ab in REGS:
    CL[ab] = np.isin(ar6, [i for i, a in AB.items() if a == ab])


def annual(flag, months):
    yrs = pd.DatetimeIndex(months).year
    uy = np.unique(yrs)
    return np.stack([flag[yrs == y].sum(0) for y in uy]).astype(float), uy


def ts(y, x):
    return pmk.sens_slope(np.asarray(y, float)).slope * 10


def hrp(y):
    return pmk.hamed_rao_modification_test(np.asarray(y, float)).p


def accel(y, yrs, nb=1000):
    k = yrs >= 1979
    y, t = y[k], yrs[k].astype(float)
    X = np.column_stack([np.ones_like(t), t - t.mean(), (t - t.mean()) ** 2])
    g, _ = glsar(y, X)
    F, tb = sup_f(y, t)
    lin = OLS(y, np.column_stack([np.ones_like(t), t - t[0]])).fit()
    phi, sig = ar1_fit(lin.resid)
    Fb = np.array([sup_f(lin.fittedvalues + ar1_noise(len(y), phi, sig), t)[0] for _ in range(nb)])
    return g.pvalues[2], (1 + (Fb >= F).sum()) / (nb + 1), tb


rows, series = [], {}
heat = {"e5": H["hw_e5"], "be": H["hw_be"]}
for dn in ("e5", "cru", "gpcc_cruPET"):
    dm = pd.DatetimeIndex(Dd[f"{dn}_months"])
    kh = np.isin(hm, dm)
    common = Dd["e5_valid"] & Dd["cru_valid"] & Dd["gpcc_cruPET_valid"]
    for hn, hf in heat.items():
        for key in ("actual", "P_only", "PET_only"):
            comp = hf[kh] & Dd[f"{dn}_{key}"]
            A, yrs = annual(comp, dm)
            Ad, _ = annual(Dd[f"{dn}_{key}"], dm)
            n = len(yrs); nper = 30
            for g, m in CL.items():
                mm = m & common
                if mm.sum() < 5:
                    continue
                for var, X in (("compound", A), ("drought", Ad)):
                    if var == "drought" and hn == "be":
                        continue  # drought does not depend on the heat source
                    y = X[:, mm] @ w[mm] / w[mm].sum()
                    kk = yrs >= 1979
                    rec = dict(heat=hn, drought=dn, key=key, group=g, var=var, n_cells=int(mm.sum()),
                               early=y[:nper].mean(), late=y[-nper:].mean(),
                               pct=100 * (y[-nper:].mean() / y[:nper].mean() - 1),
                               ts_1979=ts(y[kk], yrs[kk]), hr_p_1979=hrp(y[kk]), ts_full=ts(y, yrs))
                    if key == "actual" and g == "land":
                        rec["quad_p"], rec["supF_p"], rec["supF_break"] = accel(y, yrs)
                        series[f"{hn}x{dn}|{var}"] = pd.Series(y, index=yrs)
                    rows.append(rec)
    print("done drought", dn, flush=True)

# heat alone: ERA5 vs Berkeley
Ae, yrs = annual(H["hw_e5"], hm); Ab, _ = annual(H["hw_be"], hm)
hrows = []
for g, m in CL.items():
    if m.sum() < 5:
        continue
    ye, yb = Ae[:, m] @ w[m] / w[m].sum(), Ab[:, m] @ w[m] / w[m].sum()
    kk = yrs >= 1979
    hrows.append(dict(group=g, r_annual=np.corrcoef(ye, yb)[0, 1], e5_ts_full=ts(ye, yrs), be_ts_full=ts(yb, yrs),
                      e5_ts_1979=ts(ye[kk], yrs[kk]), be_ts_1979=ts(yb[kk], yrs[kk]),
                      e5_pct=100 * (ye[-30:].mean() / ye[:30].mean() - 1), be_pct=100 * (yb[-30:].mean() / yb[:30].mean() - 1)))
    if g == "land":
        series["e5|heat"] = pd.Series(ye, index=yrs); series["be|heat"] = pd.Series(yb, index=yrs)
# cell-level heat agreement: trend sign of annual heat months, full window
de = Ae[-30:].mean(0) - Ae[:30].mean(0); db = Ab[-30:].mean(0) - Ab[:30].mean(0)
cellsum = dict(frac_area_same_sign_change=float((w * (np.sign(de) == np.sign(db))).sum() / w.sum()),
               corr_cell_change=float(np.corrcoef(de, db)[0, 1]),
               area_share_of_1deg_land_kept=None)

df = pd.DataFrame(rows); df.to_csv(OUT / "factorial.csv", index=False)
hd = pd.DataFrame(hrows); hd.to_csv(OUT / "heat_e5_vs_be.csv", index=False)
pd.DataFrame(series).to_csv(OUT / "land_series.csv")
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_rows", 300)
print("\n=== heat months: ERA5 vs Berkeley (1951-2023, same cells, same missing days)\n", hd.to_string(index=False))
print("cell-level heat change (1994-2023 minus 1951-1980):", cellsum)
core = df[(df.key == "actual") & (df.group == "land")]
print("\n=== land compound & drought, actual\n", core[["heat", "drought", "var", "early", "late", "pct", "ts_1979", "hr_p_1979", "ts_full", "quad_p", "supF_p", "supF_break"]].to_string(index=False))
cls = df[(df.key == "actual") & (df["var"] == "compound") & df.group.isin(["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands", "land"])]
print("\n=== compound trend (full window) by aridity class\n", cls.pivot_table(index="group", columns=["heat", "drought"], values="ts_full").to_string())
pv = cls.pivot_table(index="group", columns=["heat", "drought"], values="ts_full")
print("hyper-arid/humid ratio:\n", (pv.loc["hyper-arid"] / pv.loc["humid"]).to_string())
att = df[(df["var"] == "drought") & df.group.isin(["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "land"])]
print("\n=== drought trend (full window): actual / P-only / PET-only\n", att.pivot_table(index="group", columns=["drought", "key"], values="ts_full").to_string())
reg = df[(df.key == "actual") & (df["var"] == "compound") & df.group.isin(REGS)]
print("\n=== regional compound trend since 1979\n", reg.pivot_table(index="group", columns=["heat", "drought"], values="ts_1979").to_string())
