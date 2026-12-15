"""P: per-pixel trend significance with autocorrelation and multiplicity control (audit item 9; R1, E.1).

The submitted maps and land shares (compound: significant increase over 64.6% of land, decrease 1.3%) use
the uncorrected per-pixel Mann-Kendall test. Here, per land cell (ERA5, submitted definition):
  1. naive MK (reproduces the submitted shares);
  2. MK with the AR(1)-model Hamed-Rao variance factor and bias-corrected phi (robust_stats.p_trend, the
     size-correct test), still uncorrected for multiplicity;
  3. (2) plus Benjamini-Hochberg FDR at q = 0.10 over land (Wilks 2016: alpha_FDR = 2 alpha_global).
Direction from the MK S (Theil-Sen is exactly 0 on most cells because counts are zero-inflated).
Windows 1950-2025 and 1979-2025; variables compound, heat, drought. Also the share of land whose
period-mean change (1996-2025 minus 1950-1979) is positive.
Outputs analysis_data/pixel_significance/pixel_tests_era5.npz (per-cell z, p, sig flags) and land_shares.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit, prange

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/statistics"))
import robust_stats as RS
from scipy.stats import norm

OUT = ROOT / "analysis_data/pixel_significance"; OUT.mkdir(exist_ok=True)


@njit(parallel=True, cache=True)
def mk_kernel(Y):
    """Y (n, P) float64 -> z_naive, z_ar1, slope (per step), phi_bc for every column."""
    n, P = Y.shape
    zn = np.full(P, np.nan); za = np.full(P, np.nan); sl = np.full(P, np.nan); phb = np.full(P, np.nan)
    m = n * (n - 1) // 2
    for p in prange(P):
        x = Y[:, p]
        S = 0.0
        sl_arr = np.empty(m); k = 0
        for i in range(n - 1):
            for j in range(i + 1, n):
                d = x[j] - x[i]
                if d > 0:
                    S += 1.0
                elif d < 0:
                    S -= 1.0
                sl_arr[k] = d / (j - i); k += 1
        b = np.median(sl_arr)
        xs = np.sort(x); var = n * (n - 1) * (2 * n + 5.0); i = 0
        while i < n:
            j = i
            while j < n and xs[j] == xs[i]:
                j += 1
            t = j - i
            if t > 1:
                var -= t * (t - 1) * (2 * t + 5.0)
            i = j
        var /= 18.0
        if var <= 0:
            continue
        r = np.empty(n); mu = 0.0
        for i in range(n):
            r[i] = x[i] - b * i; mu += r[i]
        mu /= n; num = 0.0; den = 0.0
        for i in range(n):
            den += (r[i] - mu) ** 2
            if i > 0:
                num += (r[i] - mu) * (r[i - 1] - mu)
        ph = num / den if den > 0 else 0.0
        ph = ph + 2.0 * (1 + 4 * ph) / n
        ph = min(max(ph, 0.0), 0.97)
        s = 0.0
        for kk in range(1, n):
            s += (n - kk) * (n - kk - 1) * (n - kk - 2) * (6 / np.pi) * np.arcsin(ph ** kk / 2)
        f = max(1.0, 1 + 2.0 / (n * (n - 1) * (n - 2)) * s)
        sgn = 1.0 if S > 0 else (-1.0 if S < 0 else 0.0)
        zn[p] = (S - sgn) / np.sqrt(var); za[p] = (S - sgn) / np.sqrt(var * f); sl[p] = b; phb[p] = ph
    return zn, za, sl, phb


E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
lat2 = np.repeat(E["lat"], E["lon"].size)[E["cell"]]; W = np.cos(np.deg2rad(lat2)); ai = E["ai"]
c = np.load(ROOT / "analysis_data/swap/era5_1950_2025_cells.npz")
yrs = c["years"]
ann = {"compound": c["compound"].astype(np.float64), "drought": c["drought"].astype(np.float64),
       "heat": E["heat"].reshape(76, 12, -1).sum(1).astype(np.float64)}
# self-check of the kernel against robust_stats on a few cells
rng = np.random.default_rng(0)
for pidx in rng.choice(ann["compound"].shape[1], 5, replace=False):
    y = ann["compound"][:, pidx]
    zn, za, sl, ph = mk_kernel(np.ascontiguousarray(y[:, None]))
    if np.std(y) > 0:
        assert abs(2 * norm.sf(abs(zn[0])) - RS.p_naive(y)) < 1e-9 and abs(2 * norm.sf(abs(za[0])) - RS.p_trend(y)[0]) < 1e-9
print("kernel matches robust_stats", flush=True)
classes = {"land": np.ones(ai.size, bool), "hyper-arid": ai < 0.05, "drylands": ai < 0.65, "humid": ai >= 0.65}
save, rows = {}, []
for var, A in ann.items():
    for win, k in (("1950-2025", yrs >= 1950), ("1979-2025", yrs >= 1979)):
        zn, za, sl, ph = mk_kernel(np.ascontiguousarray(A[k]))
        pn, pa = 2 * norm.sf(np.abs(zn)), 2 * norm.sf(np.abs(za))
        fdr, pc = RS.fdr_bh(pa, 0.10)
        save.update({f"{var}_{win}_z": za.astype(np.float32), f"{var}_{win}_p": pa.astype(np.float32),
                     f"{var}_{win}_sigfdr": fdr, f"{var}_{win}_signaive": pn < 0.05})
        for g, gm in classes.items():
            w = W * gm * np.isfinite(zn); ws = w.sum()
            rec = dict(var=var, window=win, group=g,
                       naive_inc=float((w * ((pn < 0.05) & (zn > 0))).sum() / ws), naive_dec=float((w * ((pn < 0.05) & (zn < 0))).sum() / ws),
                       ar1_inc=float((w * ((pa < 0.05) & (za > 0))).sum() / ws), ar1_dec=float((w * ((pa < 0.05) & (za < 0))).sum() / ws),
                       ar1fdr_inc=float((w * (fdr & (za > 0))).sum() / ws), ar1fdr_dec=float((w * (fdr & (za < 0))).sum() / ws),
                       p_crit_fdr=pc, median_phi_bc=float(np.nanmedian(ph[gm])))
            if win == "1950-2025":
                ch = A[(yrs >= 1996)].mean(0) - A[(yrs <= 1979)].mean(0)
                rec["change_pos"] = float((w * (ch > 0)).sum() / ws); rec["change_neg"] = float((w * (ch < 0)).sum() / ws)
            rows.append(rec)
        print(var, win, "done", flush=True)
np.savez_compressed(OUT / "pixel_tests_era5.npz", cell=E["cell"], **save)
df = pd.DataFrame(rows); df.to_csv(OUT / "land_shares.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
print(df.to_string(index=False))
