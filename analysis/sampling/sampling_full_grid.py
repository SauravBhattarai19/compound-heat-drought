"""Supplementary Note 2 / Fig. 1 / Table 'sampling' of the 24-hour version (2027-01-01): what four instead of 24 hourly values a day,
and a daily instead of a monthly evapotranspiration step, do to the record, on every non-Antarctic land cell.
  6h   : 00/06/12/18 UTC samples, daily ET0 step  (the record as submitted; analysis_data/h24/exp_submitted.npz)
  24hd : all 24 hourly values, daily ET0 step     (isolates the sampling)
  24h  : all 24 hourly values, monthly ET0 step with soil heat flux (this study)
Aridity classes are those of the 24-hour record. Outputs: analysis_data/text_checks/sampling_full_{units,agreement,series}.csv
and sampling_full_inputs.txt (bias of Tmax, P, PET). Run from the repository root."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; TX4 = ROOT / ".tasmax_cache_4h/1950_2025"      # daily Tmax cache of release v1.1.2
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "analysis/statistics")]
import robust_stats as RS
from chd import drylands, regions
H = ROOT / "analysis_data/h24"; OUT = ROOT / "analysis_data/text_checks"; YR = np.arange(1950, 2026)
E = np.load(ROOT / "analysis_data/cache/era5_land.npz"); O = np.load(ROOT / "analysis_data/cache/era5_land_4h.npz"); assert (E["cell"] == O["cell"]).all()
cell, ai, ar6 = E["cell"], E["ai"], E["ar6"]; w = np.cos(np.deg2rad(E["lat"][cell // 1440]))
ab = dict(zip(regions.ar6_region_table().region_index, regions.ar6_region_table().abbrev))
U = {"land": np.ones(ai.size, bool)}
for i, l in enumerate(drylands.AI_CLASS_LABELS): U[l] = np.digitize(ai, drylands.AI_CLASS_EDGES[1:-1]) == i
U["drylands"] = ai < 0.65
for r in np.unique(ar6[np.isfinite(ar6)]): U["AR6:" + ab[int(r)]] = ar6 == r
EX = {"6h": "submitted", "24hd": "all24_dailyPET", "24h": "all24_monthlyPET"}; X, M = {}, {}
for k, f in EX.items():
    z = np.load(H / f"exp_{f}.npz"); X[k] = {v: z[v].astype(np.float32) for v in ("compound", "heat", "drought")}
    M[k] = {"heat": z["heat_m"], "drought": z["drought_m"], "compound": z["heat_m"] & z["drought_m"]}
rows, ser = [], {}
for u, m in U.items():
    W = w[m] / w[m].sum()
    for k in EX:
        for v, A in X[k].items():
            y = A[:, m] @ W; d = RS.period_diff(y, YR, (1950, 1979), (1996, 2025)); o = RS.ols_trend(y[YR >= 1979])
            rows.append(dict(unit=u, data=k, var=v, early=d["early_mean"], late=d["late_mean"], change=d["diff"], lo=d["diff_lo"], hi=d["diff_hi"], pct=d["pct"], p=d["p_diff"], tr79=o["slope"] * 10, p79=o["p"]))
            if u == "land": ser[f"{v}_{k}"] = y
T = pd.DataFrame(rows); T.to_csv(OUT / "sampling_full_units.csv", index=False); pd.DataFrame(ser, index=YR).to_csv(OUT / "sampling_full_series.csv")
ag = []; e, l = YR <= 1979, YR >= 1996
for ref in ("24hd", "24h"):
    for u in ("land", "hyper-arid", "drylands", "humid"):
        m = U[u]; W = w[m] / w[m].sum()
        for v in M["6h"]:
            a, b = M["6h"][v][:, m], M[ref][v][:, m]; A, B = X["6h"][v][:, m], X[ref][v][:, m]; ca, cb = A[l].mean(0) - A[e].mean(0), B[l].mean(0) - B[e].mean(0)
            ag.append(dict(against=ref, unit=u, var=v, same_class_pct=100 * (a == b).mean(0) @ W, shared_months_pct=100 * ((a & b).sum(0) @ W) / (b.sum(0) @ W),
                           r_cell_change=np.corrcoef(ca, cb)[0, 1], same_sign_pct=100 * (np.sign(ca) == np.sign(cb)) @ W))
ag = pd.DataFrame(ag); ag.to_csv(OUT / "sampling_full_agreement.csv", index=False)
# ---- inputs: Tmax bias from the submitted daily cache, P and PET from the two land files ---------------------------------------
tx = np.load(TX4 / "tx.npy", mmap_mode="r"); yy = pd.DatetimeIndex(np.load(TX4 / "times_ns.npy").astype("datetime64[ns]")).year.values
def ann(y):
    k = np.flatnonzero(yy == y); s = np.zeros(cell.size)
    for t in k: s += tx[t].reshape(-1)[cell]
    return s / k.size
with ThreadPoolExecutor(16) as ex: t6 = np.array(list(ex.map(ann, YR)))
d = np.load(H / "heat.npz")["tmax_annual"].astype(np.float64) - t6; W = w / w.sum(); mb = d.mean(0); sl = np.polyfit(YR, d, 1)[0] * 10
q = lambda x, p: np.interp(p, np.cumsum(W[np.argsort(x)]), np.sort(x))
s = [f"Tmax 24h minus 6h: land mean {mb @ W:.3f} K, IQR over land {q(mb, .25):.2f}-{q(mb, .75):.2f}; its trend {sl @ W:+.4f} K/decade, IQR {q(sl, .25):+.4f} to {q(sl, .75):+.4f}"]
for v in ("P", "PET"):
    a, b = O[v].astype(np.float64), E[v].astype(np.float64); r = [np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(0, cell.size, 25)]
    s.append(f"{v}: land mean 6h {12 * a.mean(0) @ W:.1f}, this study {12 * b.mean(0) @ W:.1f} mm/yr; monthly r per cell mean {np.nanmean(r):.3f}; |total diff| median {100 * np.median(np.abs(a.sum(0) / b.sum(0) - 1)):.1f}%")
(OUT / "sampling_full_inputs.txt").write_text("\n".join(s) + "\n"); print("\n".join(s))
pd.set_option("display.width", 200, "display.float_format", "{:.3f}".format)
print(T[~T.unit.str.startswith("AR6")].pivot_table(index=["var", "unit"], columns="data", values=["change", "pct", "tr79"], sort=False).to_string()); print(ag.to_string(index=False))
c = T[T.unit.str.startswith("AR6")].pivot_table(index=["var", "unit"], columns="data", values="change"); print("regional changes, r(6h, 24h):", {v: round(c.loc[v].corr().loc["6h", "24h"], 3) for v in ("compound", "heat", "drought")})
