"""L: timing and size of the ERA5 precipitation drift relative to gauge analyses (audit item 3; R1 / Wang et al. 2026).

Series: annual ERA5 minus gauge precipitation, as % of the gauge 1979-end mean, cos-lat weighted over
(a) all analysis land, (b) cells where the gauge product has station support in >= 90% of months
(CRU `stn` > 0; GPCC `numgauge` > 0 share stored by A/prep_alt.py), (c) each AR6 region (support cells).
Gauge products: CRU TS 4.10 (1950-2025), GPCC FDM v2022 (1950-2020).
Tests on 1979-end (the satellite era, where Wang et al. locate the problem):
  step model  y = a + b t + d 1[t >= tau] with tau profiled over the central 70%; sup-F vs the linear
              model with a parametric bootstrap under linear trend + AR(1) noise (bias-corrected phi);
  period difference 1979-1995 vs 2003-end (effective-n p, robust_stats.period_diff);
  Theil-Sen trend of the difference with the AR(1)-model p (robust_stats.p_trend).
Outputs: analysis_data/audit/era5_minus_gauge_annual.csv, era5_minus_gauge_tests.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import OLS

HERE = Path(__file__).parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import robust_stats as RS
from chd import regions

OUT = ROOT / "analysis_data" / "audit"; OUT.mkdir(exist_ok=True)
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
lat2 = np.repeat(E["lat"], E["lon"].size)[E["cell"]]; W = np.cos(np.deg2rad(lat2)); ar6 = E["ar6"]
P = E["P"]; t = pd.DatetimeIndex(E["time"])
TAB = regions.ar6_region_table(); AB = dict(zip(TAB.region_index, TAB.abbrev))


def step_test(y, tt, B=1000, seed=0):
    n = y.size; X0 = np.column_stack([np.ones(n), tt - tt[0]])
    def best(yy):
        r0 = np.sum(OLS(yy, X0).fit().resid ** 2); bestF, bt = -np.inf, None
        for i in range(int(np.ceil(0.15 * n)), int(np.floor(0.85 * n))):
            X1 = np.column_stack([X0, (tt >= tt[i]).astype(float)])
            r1 = np.sum(OLS(yy, X1).fit().resid ** 2); F = (r0 - r1) / (r1 / (n - 3))
            if F > bestF:
                bestF, bt = F, tt[i]
        return bestF, bt
    F, tau = best(y)
    lin = OLS(y, X0).fit(); ph = RS.phi_bc(y); sig = np.std(lin.resid, ddof=2) * np.sqrt(1 - ph ** 2)
    rng = np.random.default_rng(seed); Fb = np.empty(B)
    for k in range(B):
        e = np.zeros(n + 30); x = rng.normal(0, sig, n + 30)
        for i in range(1, n + 30):
            e[i] = ph * e[i - 1] + x[i]
        Fb[k] = best(lin.fittedvalues + e[30:])[0]
    X1 = np.column_stack([X0, (tt >= tau).astype(float)])
    d = OLS(y, X1).fit().params[2]
    return dict(step_year=int(tau), step_size=float(d), supF=float(F), p_step=float((1 + np.sum(Fb >= F)) / (B + 1)))


rows, ann = [], {}
for nm, fn, y1 in (("GPCC", "gpcc", 2020), ("CRU", "cru_pre", 2025)):
    d = np.load(ROOT / f"analysis_data/cache/{fn}_land.npz"); X = d["X"]; tt = pd.DatetimeIndex(d["time"]); sup = d["support"]
    k = t.year <= y1; assert (t[k] == tt).all()
    yrs = np.unique(tt.year)
    Ea = np.stack([P[k][tt.year == y].sum(0) for y in yrs]); Ga = np.stack([X[tt.year == y].sum(0) for y in yrs])
    fin = np.isfinite(Ga).all(0)
    units = {"land (all cells)": fin, "land (support >= 0.9)": fin & (sup >= 0.9)}
    for ri, ab in AB.items():
        m = fin & (sup >= 0.9) & (ar6 == ri)
        if m.sum() >= 200:
            units[ab] = m
    for u, m in units.items():
        w = W * m
        e, g = Ea @ w / w.sum(), Ga @ w / w.sum()
        k79 = yrs >= 1979
        y = 100 * (e - g) / g[k79].mean()
        ann[f"{nm}|{u}"] = pd.Series(y, index=yrs)
        st = step_test(y[k79], yrs[k79].astype(float), B=300 if u.startswith("land") is False else 1000)
        pdif = RS.period_diff(y, yrs, (1979, 1995), (2003, y1))
        tr = RS.trend_tests(y[k79], B=500)
        rows.append(dict(gauge=nm, unit=u, area_share=float(w.sum() / W.sum()), n_cells=int(m.sum()),
                         offset_1979_1995=pdif["early_mean"], offset_2003_end=pdif["late_mean"], change=pdif["diff"],
                         change_lo=pdif["diff_lo"], change_hi=pdif["diff_hi"], p_change=pdif["p_diff"],
                         trend79_pct_per_dec=tr["ts"] * 10, p_trend79=tr["p_trend"], **st))
        print(nm, u, f"change {pdif['diff']:+.1f} (p={pdif['p_diff']:.3g}); step {st['step_year']} {st['step_size']:+.1f} p={st['p_step']:.3f}", flush=True)
pd.DataFrame(ann).to_csv(OUT / "era5_minus_gauge_annual.csv")
df = pd.DataFrame(rows); df.to_csv(OUT / "era5_minus_gauge_tests.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
print(df.to_string(index=False))
