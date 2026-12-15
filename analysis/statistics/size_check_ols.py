"""Empirical size (false-positive rate at alpha = 0.05 and 0.01) of the two tests the revision uses for AGGREGATE
annual series after adopting Reviewer 1's recommendation (R1.5: OLS rather than Theil-Sen for the land-mean and other
aggregate series), 2026-12-02:

  ols_ar1_t   OLS slope; residual lag-1 autocorrelation phi, bias-corrected phi_bc = phi + 2(1 + 4 phi)/n (as for
              every other test in robust_stats); standard error inflated by sqrt((1 + phi_bc)/(1 - phi_bc)), i.e. the
              AR(1) effective sample size n_e = n (1 - phi_bc)/(1 + phi_bc) (Bretherton et al. 1999); Student t with
              n_e - 2 degrees of freedom (at least 1).
  period_t    difference of two period means; each period's variance from its residuals about a within-period line,
              inflated by (1 + phi_bc)/(1 - phi_bc); Student t with Welch-Satterthwaite degrees of freedom from the
              two effective sample sizes (n_e - 2 each, at least 1).
  period_z    the same with the normal approximation (robust_stats.period_diff before 2026-12-02), for comparison.
  ols_naive   OLS t-test with no autocorrelation correction, for comparison.

Null: no trend / no difference, AR(1) noise with phi in {0, 0.2, 0.4, 0.6, 0.8}; Gaussian, and zero-inflated counts
(Poisson with an AR(1) log-intensity, mean about 1 per year, like regional compound-month series).
Designs: the series lengths and period pairs used in the paper.
Output: analysis_data/audit/size_check_ols.csv
Run: python3 analysis/statistics/size_check_ols.py   (about a minute)
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis_data/audit/size_check_ols.csv"
B = 20000


def ar1(B, n, phi, rng, burn=60):
    x = rng.normal(size=(B, n + burn)); e = np.zeros_like(x)
    for k in range(1, n + burn):
        e[:, k] = phi * e[:, k - 1] + x[:, k]
    return e[:, burn:] * np.sqrt(1 - phi ** 2)


def noise(B, n, phi, kind, rng):
    e = ar1(B, n, phi, rng)
    return e if kind == "gauss" else rng.poisson(np.exp(-0.3 + 0.6 * e)).astype(float)


def lag1(r):
    r = r - r.mean(1, keepdims=True)
    return (r[:, 1:] * r[:, :-1]).sum(1) / (r * r).sum(1)


def phi_bc(r):
    n = r.shape[1]; ph = lag1(r)
    return np.clip(ph + 2 * (1 + 4 * ph) / n, 0.0, 0.97)


def ols_fit(Y):
    n = Y.shape[1]; t = np.arange(n) - (n - 1) / 2
    b = (Y * t).sum(1) / (t * t).sum()
    r = Y - Y.mean(1, keepdims=True) - b[:, None] * t
    return b, r, (t * t).sum()


def ols_ar1_t(Y):
    n = Y.shape[1]; b, r, stt = ols_fit(Y)
    ph = phi_bc(r); f = (1 + ph) / (1 - ph)
    se = np.sqrt((r * r).sum(1) / (n - 2) / stt * f)
    df = np.maximum(n / f - 2, 1.0)
    return 2 * tdist.sf(np.abs(b) / se, df)


def ols_naive(Y):
    n = Y.shape[1]; b, r, stt = ols_fit(Y)
    se = np.sqrt((r * r).sum(1) / (n - 2) / stt)
    return 2 * tdist.sf(np.abs(b) / se, n - 2)


def period(Y, ke, kl):
    v, dfs, means = [], [], []
    for k in (ke, kl):
        y = Y[:, k]; n = y.shape[1]
        _, r, _ = ols_fit(y)
        ph = phi_bc(r); f = (1 + ph) / (1 - ph)
        v.append((r * r).sum(1) / (n - 2) / n * f); dfs.append(np.maximum(n / f - 2, 1.0)); means.append(y.mean(1))
    d = means[1] - means[0]; se = np.sqrt(v[0] + v[1])
    dfw = (v[0] + v[1]) ** 2 / (v[0] ** 2 / dfs[0] + v[1] ** 2 / dfs[1])
    from scipy.stats import norm
    return 2 * tdist.sf(np.abs(d) / se, dfw), 2 * norm.sf(np.abs(d) / se)


TREND = {"1979-2025 (n=47)": 47, "1950-1978 (n=29)": 29, "1979-2020 (n=42)": 42, "1983-2020 (n=38)": 38}
PERIOD = {"1950-1979 vs 1996-2025": (np.arange(1950, 2026), (1950, 1979), (1996, 2025)),
          "1951-1980 vs 1991-2020": (np.arange(1951, 2021), (1951, 1980), (1991, 2020)),
          "1983-2001 vs 2002-2020": (np.arange(1983, 2021), (1983, 2001), (2002, 2020))}
rows = []
for kind in ("gauss", "counts"):
    for phi in (0.0, 0.2, 0.4, 0.6, 0.8):
        for lab, n in TREND.items():
            rng = np.random.default_rng(abs(hash((kind, phi, lab))) % 2 ** 32)
            Y = noise(B, n, phi, kind, rng)
            for test, p in (("ols_ar1_t", ols_ar1_t(Y)), ("ols_naive", ols_naive(Y))):
                rows.append(dict(test=test, design=lab, noise=kind, phi=phi, size_5=float((p < 0.05).mean()),
                                 size_1=float((p < 0.01).mean())))
        for lab, (yrs, e, l) in PERIOD.items():
            rng = np.random.default_rng(abs(hash((kind, phi, lab, "p"))) % 2 ** 32)
            Y = noise(B, yrs.size, phi, kind, rng)
            ke = (yrs >= e[0]) & (yrs <= e[1]); kl = (yrs >= l[0]) & (yrs <= l[1])
            pt, pz = period(Y, ke, kl)
            for test, p in (("period_t", pt), ("period_z", pz)):
                rows.append(dict(test=test, design=lab, noise=kind, phi=phi, size_5=float((p < 0.05).mean()),
                                 size_1=float((p < 0.01).mean())))
df = pd.DataFrame(rows); df.to_csv(OUT, index=False)
pd.set_option("display.width", 200)
print(df.pivot_table(index=["test", "design", "noise"], columns="phi", values="size_5").round(3).to_string())
