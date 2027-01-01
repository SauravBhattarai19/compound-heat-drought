"""Paper metrics for the submitted inputs and each 24-hour experiment whose inputs exist -> analysis_data/h24/*.csv
usage: python compare_24h.py [experiment ...]     (one process per experiment; then `python compare_24h.py table`)"""
import sys, time
import numpy as np, pandas as pd
from scipy.special import ndtri
import common as K
sys.path.insert(0, str(K.ROOT / "analysis/statistics"))
import robust_stats as RS
from chd import spei as S, drylands, regions
EXPS = {  # name: (P, PET, heat): 4 = submitted 6-hourly samples, 24 = all hours; PET 24d daily step, 24m monthly step + G
    "submitted": ("4", "4", "4"), "heat24": ("4", "4", "24"), "P24": ("24", "4", "4"), "heat24_P24": ("24", "4", "24"),
    "all24_dailyPET": ("24", "24d", "24"), "all24_monthlyPET": ("24", "24m", "24")}
YR = np.arange(1950, 2026); EL = ((1950, 1979), (1996, 2025))


def run(exp):
    t0 = time.time(); p, e, h = EXPS[exp]; E = np.load(K.DR / "cache/era5_land_4h.npz")   # release v1.1.2
    P = (E["P"] if p == "4" else np.load(K.OUT / "P.npz")["P"]).astype(np.float64)
    PET = (E["PET"] if e == "4" else np.load(K.OUT / "PET.npz")[{"24d": "daily", "24m": "monthly"}[e]]).astype(np.float64)
    heat = E["heat"] if h == "4" else np.load(K.OUT / "heat.npz")["heat"]
    N = P.shape[1]; dr = {k: np.zeros((912, N), bool) for k in ("actual", "P_only", "PET_only")}; mo = np.arange(912) % 12
    for m in range(12):
        i = mo == m; D = P[i] - PET[i]
        xi, a, k, l2 = S._glo_params(*S._pwm(np.sort(D, axis=0)))
        v = np.isfinite(xi) & np.isfinite(a) & np.isfinite(k) & (a > 0) & (l2 > 0) & (np.abs(k) < 1); assert v.all()
        for key, X in (("actual", D), ("P_only", P[i] - PET[i].mean(0)), ("PET_only", P[i].mean(0) - PET[i])):
            dr[key][i] = ndtri(np.clip(S._glo_cdf(X, xi, a, k), 1e-6, 1 - 1e-6)) <= K.C.DROUGHT_THRESHOLD
    yr = lambda x: x.reshape(76, 12, N).sum(1).astype(np.uint8)
    np.savez(K.OUT / f"exp_{exp}.npz", drought_m=dr["actual"], heat_m=heat, heat=yr(heat), drought=yr(dr["actual"]), compound=yr(dr["actual"] & heat),
             compound_P_only=yr(dr["P_only"] & heat), compound_PET_only=yr(dr["PET_only"] & heat),
             drought_P_only=yr(dr["P_only"]), drought_PET_only=yr(dr["PET_only"]))
    print(exp, "%.0fs" % (time.time() - t0), flush=True)


def table():
    E = np.load(K.DR / "cache/era5_land_4h.npz"); ai, ar6 = E["ai"], E["ar6"]
    w = np.cos(np.deg2rad(np.repeat(E["lat"], 1440)[E["cell"]]))
    U = {"land": ai == ai}
    U["land"] = np.ones(ai.size, bool)
    for i, l in enumerate(drylands.AI_CLASS_LABELS): U[l] = (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
    U["drylands (AI<0.65)"] = ai < 0.65
    for _, r in regions.ar6_region_table().iterrows():
        if (ar6 == r["region_index"]).sum() >= 50: U["AR6 " + r["abbrev"]] = ar6 == r["region_index"]
    k0, k1 = [(YR >= a) & (YR <= b) for a, b in EL]; rows, agree = [], []; ref = None
    for exp in EXPS:
        f = K.OUT / f"exp_{exp}.npz"
        if not f.exists(): continue
        z = np.load(f); X = {v: z[v].astype(np.float32) for v in z.files if not v.endswith("_m")}
        X["_c"] = z["drought_m"] & z["heat_m"]; mon = {"heat": z["heat_m"], "drought": z["drought_m"], "compound": X.pop("_c")}
        if exp == "submitted": ref, refX = mon, X
        for u, m in U.items():
            for v, A in X.items():
                y = A[:, m] @ w[m] / w[m].sum(); d = RS.period_diff(y, YR, *EL); o = RS.ols_trend(y[YR >= 1979])
                rows.append(dict(exp=exp, unit=u, var=v, early=d["early_mean"], late=d["late_mean"], change=d["diff"], lo=d["diff_lo"], hi=d["diff_hi"],
                                 pct=d["pct"], p=d["p_diff"], tr79=o["slope"] * 10, p79=o["p"]))
        if exp != "submitted":
            for u in list(U)[:7]:
                m = U[u]; W = w[m] / w[m].sum()
                for v in mon:
                    a, b = ref[v][:, m], mon[v][:, m]; ca = refX[v][k1][:, m].mean(0) - refX[v][k0][:, m].mean(0); cb = X[v][k1][:, m].mean(0) - X[v][k0][:, m].mean(0)
                    agree.append(dict(exp=exp, unit=u, var=v, same_class=float((a == b).mean(0) @ W), event_overlap=float((a & b).sum(0) @ W / ((a | b).sum(0) @ W)),
                                      r_cell_change=float(np.corrcoef(ca, cb)[0, 1]), same_sign=float((np.sign(ca) == np.sign(cb)) @ W)))
    T, A = pd.DataFrame(rows), pd.DataFrame(agree); T.to_csv(K.OUT / "units.csv", index=False); A.to_csv(K.OUT / "agreement.csv", index=False)
    pd.set_option("display.width", 220, "display.float_format", "{:.3f}".format)
    q = T[~T.unit.str.startswith("AR6") & T["var"].isin(["compound", "heat", "drought"])]
    for c in ("change", "pct", "tr79"): print("==", c); print(q.pivot_table(index=["var", "unit"], columns="exp", values=c, sort=False).to_string())
    if len(A): print("== agreement with the submitted run"); print(A[A.unit.isin(["land", "Hyper-arid", "hyper-arid", "humid"])].to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1:] == ["table"]: table()
    else:
        for x in sys.argv[1:]: run(x)
