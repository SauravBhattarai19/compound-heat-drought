"""M: every precipitation / PET data set on ONE window and ONE set of cells (audit item 2; R1, E.1).

Fixes the window-mixed ranges of A/H (AUDIT_REPORT B2, B9). Same method as A/run_swap.py (submitted
definition: SPEI-1 GLO/L-moments calibrated on the window, drought SPEI-1 <= -1, compound = ERA5 heatwave
month AND drought; P-only and PET-only counterfactuals through the actual-D fit), but:
  W1 = 1951-2020, global analysis land, on the cells valid in EVERY experiment:
       ERA5, CRU-P (CRU TS P + ERA5 ET0), CRU-full (CRU TS P + CRU TS PET), GPCC-P, ERA5 P + ERA5 pev.
       Periods 1951-1980 vs 1991-2020; trends 1951-2020 and 1979-2020.
  W2 = 1983-2020, 60S-60N (CHIRPS footprint), cells valid in every experiment:
       ERA5, CRU-P, CRU-full, GPCC-P, CHIRPS-P; Africa additionally TAMSAT-P (on TAMSAT cells).
       Periods 1983-2001 vs 2002-2020; trend 1983-2020.
All statistics use statistics/robust_stats (since 2026-12-02: OLS trends with AR(1)-adjusted t, effective-n period
difference with t). `python run_common.py --from-cache [W ...]` rebuilds the tables from cells_<W>.npz.
Outputs analysis_data/same_window/: cells_<W>.npz (per-cell annual counts), table_<W>.csv (all groups),
accel_<W>.csv (acceleration tests on land/drylands/humid/hyper-arid).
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

OUT = ROOT / "analysis_data/same_window"; OUT.mkdir(exist_ok=True)
t0 = time.time()
WINDOWS = {
    "W1_1951_2020": dict(y0=1951, y1=2020, early=(1951, 1980), late=(1991, 2020), mask=None,
                         exps={"ERA5": ("era5_P", "era5_PET"), "CRU-P": ("cru_pre", "era5_PET"), "CRU-full": ("cru_pre", "cru_pet"),
                               "GPCC-P": ("gpcc", "era5_PET"), "ERA5-pev": ("era5_P", "era5_pev")}),
    "W2_1983_2020": dict(y0=1983, y1=2020, early=(1983, 2001), late=(2002, 2020), mask="chirps",
                         exps={"ERA5": ("era5_P", "era5_PET"), "CRU-P": ("cru_pre", "era5_PET"), "CRU-full": ("cru_pre", "cru_pet"),
                               "GPCC-P": ("gpcc", "era5_PET"), "CHIRPS-P": ("chirps", "era5_PET"), "TAMSAT-P": ("tamsat", "era5_PET")}),
}
KEYS = ("actual", "P_only", "PET_only")


def drought_flags(P, PET):
    T, N = P.shape
    ok = np.isfinite(P).all(0) & np.isfinite(PET).all(0)
    D = (P - PET).astype(np.float64); m = np.arange(T) % 12
    out = {k: np.zeros((T, N), bool) for k in KEYS}; valid = ok.copy()
    for mm in range(12):
        i = m == mm
        xi, a, kap, l2 = S._glo_params(*S._pwm(np.sort(np.where(ok, D[i], 0.0), axis=0)))
        v = np.isfinite(xi) & np.isfinite(a) & np.isfinite(kap) & (a > 0) & (l2 > 0) & (np.abs(kap) < 1)
        valid &= v
        Pc, Ec = np.nanmean(P[i], 0), np.nanmean(PET[i], 0)
        for k, Dx in (("actual", D[i]), ("P_only", P[i] - Ec), ("PET_only", Pc - PET[i])):
            out[k][i] = ndtri(np.clip(S._glo_cdf(Dx, xi, a, kap), 1e-6, 1 - 1e-6)) <= -1.0
    return out, valid


def stats_row(y, yrs, cfg):
    """Period change (t, effective n) and OLS trends with AR(1)-adjusted SE (robust_stats; 2026-12-02, R1.5).
    tr_full: OLS trend over the whole window (reported only for W2 = 1983-2020, which is all post-1979);
    tr79: OLS trend 1979-end (W1)."""
    pdif = RS.period_diff(y, yrs, cfg["early"], cfg["late"])
    r = dict(early=pdif["early_mean"], late=pdif["late_mean"], change=pdif["diff"], change_lo=pdif["diff_lo"],
             change_hi=pdif["diff_hi"], pct=pdif["pct"], p_change=pdif["p_diff"])
    o = RS.ols_trend(y); r.update(tr_full=o["slope"] * 10, tr_full_lo=o["lo"] * 10, tr_full_hi=o["hi"] * 10, p_full=o["p"])
    k = yrs >= 1979
    if k.sum() < len(yrs):
        o = RS.ols_trend(y[k]); r.update(tr79=o["slope"] * 10, tr79_lo=o["lo"] * 10, tr79_hi=o["hi"] * 10, p79=o["p"])
    return r


def group_table(wname, cfg, ann, common, tam, yrs):
    """Per-group statistics from per-cell annual counts (shared by the full run and --from-cache)."""
    G = R.groups(); rows = []
    for gname, gm in G.items():
        for cells_lab, base in (("common", common), ("tamsat", tam)):
            if cells_lab == "tamsat" and not tam.any():
                continue
            m = gm & base; w = R.W * m
            if w.sum() == 0 or m.sum() < 50:
                continue
            for (lab, var, k), Aa in ann.items():
                if cells_lab == "common" and lab == "TAMSAT-P":
                    continue
                y = Aa @ w / w.sum()
                if np.nanstd(y) == 0:
                    continue
                rows.append(dict(window=wname, cells=cells_lab, group=gname, data=lab, var=var, key=k, n_cells=int(m.sum()),
                                 area_share=float(w.sum() / (R.W * gm).sum()), **stats_row(y, yrs, cfg)))
    df = pd.DataFrame(rows); df.to_csv(OUT / f"table_{wname}.csv", index=False)
    return df


def from_cache(wname):
    """Rebuild table_<W>.csv from cells_<W>.npz without refitting SPEI (statistics-only update)."""
    C = np.load(OUT / f"cells_{wname}.npz")
    ann = {tuple(k.split("|")): C[k].astype(np.float64) for k in C.files if k.count("|") == 2}
    group_table(wname, WINDOWS[wname], ann, C["common"], C["tamsat_common"], C["years"])
    print(wname, "table rebuilt from cache", f"{time.time() - t0:.0f}s", flush=True)


def run_window(wname, cfg):
    y0, y1 = cfg["y0"], cfg["y1"]
    heat, th = R.window(R.E["heat"], R.etime, y0, y1)
    ny = len(th) // 12; yrs = np.arange(y0, y0 + ny)
    flags, uses = {}, {}
    for lab, (ps, es) in cfg["exps"].items():
        P, tp = R.window(*R.load(ps), y0, y1); PET, te = R.window(*R.load(es), y0, y1)
        assert len(tp) == len(th) and (tp == th).all() and (te == th).all()
        fl, valid = drought_flags(P, PET)
        flags[lab] = {k: v.reshape(ny, 12, -1) for k, v in fl.items()}
        uses[lab] = valid
        print(wname, lab, "valid", int(valid.sum()), f"{time.time() - t0:.0f}s", flush=True)
        del P, PET, fl
    H = heat.reshape(ny, 12, -1)
    core = [l for l in cfg["exps"] if l != "TAMSAT-P"]
    common = np.logical_and.reduce([uses[l] for l in core])
    if cfg["mask"]:
        common &= np.isfinite(R.window(*R.load(cfg["mask"]), y0, y1)[0]).all(0)
    tam = uses.get("TAMSAT-P", np.zeros_like(common)) & common
    ann = {}
    for lab in flags:
        for k in KEYS:
            ann[(lab, "drought", k)] = flags[lab][k].sum(1).astype(np.int8)
            ann[(lab, "compound", k)] = (flags[lab][k] & H).sum(1).astype(np.int8)
    ann[("ERA5", "heat", "actual")] = H.sum(1).astype(np.int8)
    np.savez_compressed(OUT / f"cells_{wname}.npz", common=common, tamsat_common=tam, years=yrs,
                        **{"|".join(k): v for k, v in ann.items()})
    group_table(wname, cfg, ann, common, tam, yrs)
    G = R.groups()
    # acceleration (slope change) tests
    acc = []
    for gname in ("land", "drylands", "humid", "hyper-arid"):
        m = G[gname] & common; w = R.W * m
        for lab in [l for l in cfg["exps"] if l != "TAMSAT-P"]:
            for var in ("compound", "drought"):
                y = ann[(lab, var, "actual")] @ w / w.sum()
                k = yrs >= 1979; yy, tt = y[k], yrs[k]
                sf = RS.supf_hinge(yy, tt, B=2000, seed=1); qc, qp = RS.quad_ar1(yy)
                acc.append(dict(window=wname, group=gname, data=lab, var=var, years=f"{tt[0]}-{tt[-1]}", supF_break=sf["break_year"],
                                p_supF=sf["p"], slope_before=sf["slope_before"] * 10, slope_after=sf["slope_after"] * 10,
                                quad_coef=qc, p_quad=qp))
    pd.DataFrame(acc).to_csv(OUT / f"accel_{wname}.csv", index=False)
    print(wname, "done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--from-cache":
        for w in (args[1:] or WINDOWS):
            from_cache(w)
    else:
        for w in (args or WINDOWS):
            run_window(w, WINDOWS[w])
