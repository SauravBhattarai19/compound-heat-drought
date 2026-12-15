"""N: variance-preserving P / PET attribution of the drought- and compound-month trends (audit item 4;
R3.3 causal wording, R2 G1 P-vs-PET literature).

The submitted counterfactual holds one component at its calendar-month MEAN (D^P = P - mean PET,
D^PET = mean P - PET). That removes the component's variance as well as its trend, so the counterfactual
SPEI rarely reaches -1 where that component dominates the variance, and the two parts are far from
additive (drylands: 58% + 3% of the trend, 39% left to "both together").
Here each component keeps its full interannual variability and only its LOW-FREQUENCY CHANGE is removed,
per cell and calendar month, then the series is passed through the SAME GLO fit to the actual D:
   detrended X = X - (trend(t) - mean(trend)),   trend = cubic polynomial in time (sensitivity: linear)
   P is floored at 0 after detrending.
Experiments: actual; P_detr (precipitation change removed, PET actual); PET_detr; both_detr.
Contribution of the PET change = actual - PET_detr; of the P change = actual - P_detr; joint
(non-additive) remainder = (actual - both_detr) - the two. Reported for drought and compound months
(heat = the submitted ERA5 heatwave months): Theil-Sen trend (full, 1979-end) and the period-mean change.
Data sets: ERA5 (1950-2025), CRU-P, CRU-full, GPCC-P (1950-2020), ERA5 P + pev, CHIRPS-P (1981-2025).
Output analysis_data/counterfactual_v2/detrended_cf_<detrend>.csv
usage: python detrended_counterfactual.py [cubic|linear]
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "analysis"
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(A / "alternative_data")); sys.path.insert(0, str(A / "statistics"))
import run_swap as R
import robust_stats as RS
from chd import spei as S

OUT = ROOT / "analysis_data/counterfactual_v2"; OUT.mkdir(exist_ok=True)
DEG = {"cubic": 3, "linear": 1}[(sys.argv[1:] or ["cubic"])[0]]
TAG = "cubic" if DEG == 3 else "linear"
EXPS = {"ERA5": ("era5_P", "era5_PET", 1950, 2025), "CRU-P": ("cru_pre", "era5_PET", 1950, 2025),
        "CRU-full": ("cru_pre", "cru_pet", 1950, 2025), "GPCC-P": ("gpcc", "era5_PET", 1950, 2020),
        "ERA5-pev": ("era5_P", "era5_pev", 1950, 2025), "CHIRPS-P": ("chirps", "era5_PET", 1981, 2025)}
t0 = time.time()


def lf_anom(X, ny):
    """(T, N) monthly -> per calendar month polynomial trend anomaly (T, N) (trend minus its mean)."""
    T, N = X.shape; out = np.empty_like(X, dtype=np.float32)
    tt = np.linspace(-1, 1, ny); V = np.vander(tt, DEG + 1)
    Pinv = np.linalg.pinv(V)
    for m in range(12):
        Y = X[m::12].astype(np.float64)                     # (ny, N)
        fit = V @ (Pinv @ np.nan_to_num(Y))
        out[m::12] = (fit - fit.mean(0)).astype(np.float32)
    return out


rows = []
for lab, (ps, es, y0, y1) in EXPS.items():
    P, tp = R.window(*R.load(ps), y0, y1); PET, te = R.window(*R.load(es), y0, y1)
    heat, th = R.window(R.E["heat"], R.etime, y0, y1)
    assert (tp == th).all() and (te == th).all()
    T, N = P.shape; ny = T // 12; yrs = np.arange(y0, y0 + ny)
    ok = np.isfinite(P).all(0) & np.isfinite(PET).all(0)
    Pd = np.maximum(P - lf_anom(P, ny), 0.0); Ed = PET - lf_anom(PET, ny)
    D = (P - PET).astype(np.float64); mo = np.arange(T) % 12
    variants = {"actual": (P, PET), "P_detr": (Pd, PET), "PET_detr": (P, Ed), "both_detr": (Pd, Ed)}
    dr = {k: np.zeros((T, N), bool) for k in variants}; valid = ok.copy()
    for mm in range(12):
        i = mo == mm
        xi, a, kap, l2 = S._glo_params(*S._pwm(np.sort(np.where(ok, D[i], 0.0), axis=0)))
        valid &= np.isfinite(xi) & np.isfinite(a) & (a > 0) & (l2 > 0) & (np.abs(kap) < 1)
        for k, (pp, ee) in variants.items():
            dr[k][i] = ndtri(np.clip(S._glo_cdf((pp[i] - ee[i]).astype(np.float64), xi, a, kap), 1e-6, 1 - 1e-6)) <= -1.0
    del Pd, Ed, D
    H = heat.reshape(ny, 12, N)
    ann = {}
    for k in variants:
        ann[("drought", k)] = dr[k].reshape(ny, 12, N).sum(1).astype(np.float32)
        ann[("compound", k)] = (dr[k].reshape(ny, 12, N) & H).sum(1).astype(np.float32)
    G = R.groups()
    e_, l_ = ((1950, 1979), (1996, 2025)) if (y0, y1) == (1950, 2025) else ((y0, y0 + 29), (y1 - 29, y1)) if ny >= 60 else ((y0, y0 + ny // 2 - 1), (y0 + ny // 2, y1))
    for g, gm in G.items():
        m = gm & valid; w = R.W * m
        if m.sum() < 100:
            continue
        for var in ("drought", "compound"):
            rec = dict(data=lab, window=f"{y0}-{y1}", group=g, var=var, n_cells=int(m.sum()), periods=f"{e_[0]}-{e_[1]} vs {l_[0]}-{l_[1]}")
            for k in variants:
                y = ann[(var, k)] @ w / w.sum()
                rec[f"{k}_ts"] = RS.theil_sen(y) * 10
                rec[f"{k}_ts79"] = RS.theil_sen(y[yrs >= 1979]) * 10
                rec[f"{k}_change"] = y[(yrs >= l_[0]) & (yrs <= l_[1])].mean() - y[(yrs >= e_[0]) & (yrs <= e_[1])].mean()
                if k == "actual":
                    rec["actual_p"] = RS.p_trend(y)[0]
            for met in ("ts", "ts79", "change"):
                a_ = rec[f"actual_{met}"]
                rec[f"PETcontrib_{met}"] = a_ - rec[f"PET_detr_{met}"]
                rec[f"Pcontrib_{met}"] = a_ - rec[f"P_detr_{met}"]
                rec[f"bothcontrib_{met}"] = a_ - rec[f"both_detr_{met}"]
                rec[f"joint_{met}"] = rec[f"bothcontrib_{met}"] - rec[f"PETcontrib_{met}"] - rec[f"Pcontrib_{met}"]
            rows.append(rec)
    print(lab, f"{time.time() - t0:.0f}s", flush=True)
    del P, PET, dr, ann
df = pd.DataFrame(rows); df.to_csv(OUT / f"detrended_cf_{TAG}.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format, "display.max_rows", 200)
core = df[df.group.isin(["land", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands"])]
print(core[["data", "group", "var", "actual_ts", "PETcontrib_ts", "Pcontrib_ts", "joint_ts", "both_detr_ts", "actual_change", "PETcontrib_change", "Pcontrib_change", "joint_change"]].to_string(index=False))
