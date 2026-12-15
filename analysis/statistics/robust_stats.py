"""Robust trend statistics for annual aggregate series (audit 2026-11-03, item 1; R1 statistics).

2026-12-02 (R1.5, adopted): AGGREGATE series (land mean, aridity classes, AR6 regions, desert patches, cropland-
and population-weighted series) are now summarised by
  period_diff   difference of two period means; each period's variance from its residuals about a within-period
                line, inflated by (1 + phi_bc)/(1 - phi_bc) (AR(1) effective sample size n_e); Student t with
                Welch-Satterthwaite degrees of freedom from the two n_e - 2 (was: normal approximation, whose
                size reached 10-16% at phi = 0.8; size_check_ols.py: t gives 3-6% for Gaussian AR(1), phi <= 0.8);
  ols_trend     OLS slope (Reviewer 1's recommendation) with the standard error inflated by the same AR(1)
                factor from the OLS residuals and Student t with n_e - 2 degrees of freedom (size 4-8%,
                size_check_ols.py).
The Mann-Kendall test with the AR(1)-model Hamed-Rao factor (`p_trend`, below) is kept for SINGLE PIXELS only,
whose annual counts are small integers that are zero in many years (pixel_significance/pixel_tests.py).
Theil-Sen functions are kept for the comparison statement (OLS vs Theil-Sen) and for older scripts.

Why: pymannkendall's hamed_rao_modification_test scans ALL n-1 lags and adds every lag whose ACF
exceeds +-1.96/sqrt(n), negative long lags included. The variance factor n/n* can then fall below 1
(anti-conservative) or below 0 (p = NaN), and p = 0 / 1e-13 values result (AUDIT_REPORT B1).

What every revised number uses instead (all two-sided). The PRIMARY test is `p_trend` (AR(1)-model
Hamed-Rao, below); size_check.py shows it holds nominal size (0.03-0.06 at n = 76, 0.04-0.09 at n = 47)
for AR(1) noise with phi <= 0.8, where pymannkendall's version rejects 20-28% of true nulls and even a
block bootstrap rejects 13-21%.
  p_trend       Hamed & Rao (1998) variance factor evaluated with the rank autocorrelation of a fitted
                AR(1), rho_s(k) = (6/pi) arcsin(phi^k / 2), over all lags (no noisy sample ACF at long lags),
                floored at 1. phi = lag-1 autocorrelation of the Theil-Sen-detrended series, bias-corrected
                phi_bc = phi + 2 (1 + 4 phi) / n (the factor 2 calibrated by simulation, size_check.py), <= 0.97.
  ts_ci_ar1     95% CI of the Theil-Sen slope by Sen's (1968) rank method with Var(S) inflated by the same
                factor, so the CI and p_trend agree.
  period_diff   difference of two period means; each period's variance inflated by (1 + phi_bc)/(1 - phi_bc)
                from its residuals about a within-period line (effective sample size), normal approximation.
Diagnostics kept for comparison:
  hr_floored    Hamed & Rao (1998) correction from the significant lags among the FIRST `max_lag` (3)
                lags of the Theil-Sen-detrended ranks, with n/n* floored at 1 (autocorrelation may only
                widen the null distribution, never narrow it).
  mk_blockboot  Mann-Kendall S against a circular moving-block bootstrap of the Theil-Sen-detrended
                series (H0: no trend, same dependence). Block length from the Politis & White (2004;
                Patton et al. 2009) plug-in for an AR(1) process, b = 6^(1/3) (rho/(1-rho^2))^(2/3) n^(1/3),
                rho = lag-1 autocorrelation of the detrended series, clipped to [2, n/3].
  p_conservative  max(hr_floored, mk_blockboot): a trend is called significant only if both agree.
  ts_ci         95% CI of the Theil-Sen slope from the same circular block bootstrap of residuals around
                the Theil-Sen line (replaces the fixed 5-yr blocks of manuscript_figures._block_boot_ci).
  period_diff   difference of two period means with a block-bootstrap CI (each period resampled from its
                own residuals about a within-period line, PW block length) and a normal-approximation p.
  ols_ar1       OLS slope with AR(1) errors (GLSAR), the "linear regression" comparison R1 asked for.
Every random draw takes an explicit seed (no shared module-level RNG; AUDIT_REPORT B12).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm, rankdata


def theil_sen(y):
    """Theil-Sen slope per time step (median of pairwise slopes), NaN-free input."""
    y = np.asarray(y, float); n = y.size
    i, j = np.triu_indices(n, 1)
    return float(np.median((y[j] - y[i]) / (j - i)))


def _pairs(n):
    return np.triu_indices(n, 1)


def mk_s(y):
    y = np.asarray(y, float); i, j = _pairs(y.size)
    return float(np.sign(y[j] - y[i]).sum())


def mk_var(y):
    """Tie-corrected variance of S."""
    y = np.asarray(y, float); n = y.size
    _, t = np.unique(y, return_counts=True)
    return (n * (n - 1) * (2 * n + 5) - np.sum(t * (t - 1) * (2 * t + 5))) / 18.0


def _z(s, var):
    if var <= 0:
        return 0.0
    return (s - np.sign(s)) / np.sqrt(var)


def acf(x, nlags):
    x = np.asarray(x, float) - np.mean(x); d = np.sum(x * x)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / d for k in range(1, nlags + 1)])


def hr_factor(y, max_lag=3, floor=True):
    """Hamed-Rao n/n* from significant lags among the first max_lag (None = all n-1, as pymannkendall)."""
    y = np.asarray(y, float); n = y.size
    I = rankdata(y - np.arange(1, n + 1) * theil_sen(y))
    L = n - 1 if max_lag is None else max_lag
    a = acf(I, L); b = norm.ppf(0.975) / np.sqrt(n)
    s = sum((n - k) * (n - k - 1) * (n - k - 2) * a[k] for k in range(1, L + 1) if abs(a[k]) > b)
    f = 1 + 2.0 / (n * (n - 1) * (n - 2)) * s
    return max(f, 1.0) if floor else f


def p_naive(y):
    return float(2 * norm.sf(abs(_z(mk_s(y), mk_var(y)))))


def p_hr(y, max_lag=3, floor=True):
    f = hr_factor(y, max_lag, floor)
    if f <= 0:
        return np.nan
    return float(2 * norm.sf(abs(_z(mk_s(y), mk_var(y) * f))))


def rho1_detrended(y):
    y = np.asarray(y, float)
    r = y - theil_sen(y) * np.arange(y.size)
    return float(acf(r, 1)[1])


def pw_block(rho, n):
    """Politis-White (2004) AR(1) plug-in block length for the circular block bootstrap."""
    if not np.isfinite(rho) or rho <= 0:
        return 2
    b = 6 ** (1 / 3) * (rho / (1 - rho ** 2)) ** (2 / 3) * n ** (1 / 3)
    return int(np.clip(np.ceil(b), 2, max(2, n // 3)))


def _cbb(r, b, B, rng):
    """B circular-block-bootstrap resamples (B, n) of the 1-D array r."""
    n = r.size; nb = int(np.ceil(n / b))
    st = rng.integers(0, n, size=(B, nb))
    idx = (st[:, :, None] + np.arange(b)[None, None, :]) % n
    return r[idx.reshape(B, -1)[:, :n]]


def mk_blockboot(y, B=2000, seed=0, block=None):
    y = np.asarray(y, float); n = y.size
    r = y - theil_sen(y) * np.arange(n)
    b = block or pw_block(rho1_detrended(y), n)
    Yb = _cbb(r - r.mean(), b, B, np.random.default_rng(seed))
    i, j = _pairs(n)
    Sb = np.sign(Yb[:, j] - Yb[:, i]).sum(1)
    S = mk_s(y)
    return float((1 + np.sum(np.abs(Sb) >= abs(S))) / (B + 1)), b


def ts_ci(y, B=2000, seed=0, level=0.95):
    """Block-bootstrap CI of the Theil-Sen slope (per time step)."""
    y = np.asarray(y, float); n = y.size; t = np.arange(n)
    sl = theil_sen(y); ic = np.median(y - sl * t); fit = ic + sl * t
    b = pw_block(rho1_detrended(y), n)
    R = _cbb(y - fit, b, B, np.random.default_rng(seed))
    i, j = _pairs(n)
    Yb = fit[None] + R
    slopes = np.median((Yb[:, j] - Yb[:, i]) / (j - i), axis=1)
    a = (1 - level) / 2
    return float(np.quantile(slopes, a)), float(np.quantile(slopes, 1 - a)), b


def ols_ar1(y):
    from statsmodels.regression.linear_model import GLSAR
    y = np.asarray(y, float); t = np.arange(y.size, dtype=float)
    X = np.column_stack([np.ones_like(t), t - t.mean()])
    r = GLSAR(y, X, rho=1).iterative_fit(maxiter=20)
    return float(r.params[1]), float(r.pvalues[1]), float(r.model.rho[0])


def phi_bc(y, c=2.0):
    """Bias-corrected lag-1 autocorrelation of the Theil-Sen-detrended series."""
    y = np.asarray(y, float); n = y.size
    ph = rho1_detrended(y)
    return float(np.clip(ph + c * (1 + 4 * ph) / n, 0.0, 0.97))


def hr_factor_ar1(n, phi):
    k = np.arange(1, n)
    rs = (6 / np.pi) * np.arcsin(phi ** k / 2)
    return float(max(1.0, 1 + 2.0 / (n * (n - 1) * (n - 2)) * np.sum((n - k) * (n - k - 1) * (n - k - 2) * rs)))


def p_trend(y):
    y = np.asarray(y, float)
    f = hr_factor_ar1(y.size, phi_bc(y))
    return float(2 * norm.sf(abs(_z(mk_s(y), mk_var(y) * f)))), f


def ts_ci_ar1(y, level=0.95):
    """Sen (1968) rank-based CI of the Theil-Sen slope with the AR(1)-model variance factor."""
    y = np.asarray(y, float); n = y.size
    i, j = _pairs(n)
    sl = np.sort((y[j] - y[i]) / (j - i)); N = sl.size
    f = hr_factor_ar1(n, phi_bc(y))
    C = norm.ppf(1 - (1 - level) / 2) * np.sqrt(mk_var(y) * f)
    lo = int(np.clip(np.floor((N - C) / 2), 0, N - 1)); hi = int(np.clip(np.ceil((N + C) / 2), 0, N - 1))
    return float(sl[lo]), float(sl[hi])


def trend_tests(y, B=2000, seed=0, ci=False, ols=False, bb=True):
    """All trend statistics for one annual series (slopes per time step; multiply by 10 for /decade)."""
    y = np.asarray(y, float)
    out = dict(n=y.size, ts=theil_sen(y), ols=float(np.polyfit(np.arange(y.size), y, 1)[0]),
               rho1=rho1_detrended(y), p_naive=p_naive(y), hr_factor_pmk_all_lags=hr_factor(y, None, False),
               p_hr_pmk_all_lags=p_hr(y, None, False), hr_factor=hr_factor(y), p_hr=p_hr(y))
    out["p_trend"], out["hr_factor_ar1"] = p_trend(y)
    out["phi_bc"] = phi_bc(y)
    out["p_bb"], out["block"] = mk_blockboot(y, B, seed) if bb else (np.nan, np.nan)
    out["p_conservative"] = out["p_trend"]          # name kept for scripts written before the size check
    if ci:
        out["ts_lo"], out["ts_hi"] = ts_ci_ar1(y)
    if ols:
        out["ols_ar1"], out["p_ols_ar1"], out["ar1_rho"] = ols_ar1(y)
    return out


def ols_trend(y, level=0.95):
    """OLS slope per time step with an AR(1)-adjusted standard error (R1.5; 2026-12-02).
    phi = lag-1 autocorrelation of the OLS residuals, bias-corrected as everywhere else (phi + 2(1 + 4 phi)/n,
    clipped to [0, 0.97]); SE^2 = sum(r^2)/(n-2)/sum((t - tbar)^2) * (1 + phi)/(1 - phi); Student t with
    n_e - 2 degrees of freedom, n_e = n (1 - phi)/(1 + phi) (Bretherton et al. 1999), at least 1.
    Size at alpha = 0.05: 4-8% for Gaussian AR(1) noise, phi <= 0.8, n = 29-47 (size_check_ols.py)."""
    from scipy.stats import t as tdist
    y = np.asarray(y, float); n = y.size
    t = np.arange(n) - (n - 1) / 2.0
    b = float(np.sum(y * t) / np.sum(t * t))
    r = y - y.mean() - b * t
    ph0 = float(acf(r, 1)[1]); ph = float(np.clip(ph0 + 2 * (1 + 4 * ph0) / n, 0.0, 0.97))
    f = (1 + ph) / (1 - ph)
    se = float(np.sqrt(np.sum(r * r) / (n - 2) / np.sum(t * t) * f))
    df = max(n / f - 2.0, 1.0)
    q = float(tdist.ppf(1 - (1 - level) / 2, df))
    p = float(2 * tdist.sf(abs(b) / se, df)) if se > 0 else np.nan
    return dict(slope=b, lo=b - q * se, hi=b + q * se, p=p, se=se, phi=ph0, phi_bc=ph, n_eff=n / f, df=df)


def period_diff(y, years, early, late, dist="t"):
    """Mean(late) - mean(early). SE from each period's residuals about a within-period line, with the
    variance of the mean inflated by (1 + phi_bc) / (1 - phi_bc) (AR(1) effective sample size n_e).
    dist="t" (default since 2026-12-02): Student t with Welch-Satterthwaite df from the two (n_e - 2);
    dist="z": the normal approximation used before (kept for comparison)."""
    from scipy.stats import t as tdist
    y = np.asarray(y, float); years = np.asarray(years)
    res, var, parts = {}, 0.0, []
    for lab, (a, b_) in (("early", early), ("late", late)):
        k = (years >= a) & (years <= b_); v = y[k]; t = np.arange(v.size)
        r = v - np.polyval(np.polyfit(t, v, 1), t)
        ph = float(np.clip(acf(r, 1)[1] + 2 * (1 + 4 * acf(r, 1)[1]) / v.size, 0.0, 0.97))
        vk = r.var(ddof=2) / v.size * (1 + ph) / (1 - ph)
        var += vk; parts.append((vk, max(v.size * (1 - ph) / (1 + ph) - 2.0, 1.0)))
        res[f"{lab}_mean"] = float(v.mean()); res[f"{lab}_phi_bc"] = ph
    diff = res["late_mean"] - res["early_mean"]; se = float(np.sqrt(var))
    if dist == "t":
        num = sum(vk for vk, _ in parts) ** 2; den = sum(vk ** 2 / dk for vk, dk in parts)
        dfw = float(num / den) if den > 0 else np.inf
        res["df"] = dfw
        z = float(tdist.ppf(0.975, dfw))
        res.update(diff=diff, pct=100 * diff / res["early_mean"] if res["early_mean"] else np.nan,
                   diff_lo=diff - z * se, diff_hi=diff + z * se,
                   p_diff=float(2 * tdist.sf(abs(diff) / se, dfw)) if se > 0 else np.nan)
        return res
    z = norm.ppf(0.975)
    res.update(diff=diff, pct=100 * diff / res["early_mean"] if res["early_mean"] else np.nan,
               diff_lo=diff - z * se, diff_hi=diff + z * se, p_diff=float(2 * norm.sf(abs(diff) / se)) if se > 0 else np.nan)
    return res


def _ar1_sim(n, phi, sig, B, rng):
    x = rng.normal(0, sig, size=(B, n + 30)); e = np.zeros_like(x)
    for t in range(1, n + 30):
        e[:, t] = phi * e[:, t - 1] + x[:, t]
    return e[:, 30:]


def supf_hinge(y, years, B=1000, seed=0, trim=0.15):
    """Slope change ("acceleration") test: sup-F of a continuous hinge vs a straight line over the central
    70% of break years; p from a parametric bootstrap under linear trend + AR(1) noise (bias-corrected phi).
    Returns dict(supF, break_year, p, slope_before, slope_after) (slopes per time step)."""
    y = np.asarray(y, float); t = np.asarray(years, float); n = y.size
    X0 = np.column_stack([np.ones(n), t - t[0]])
    cand = range(int(np.ceil(trim * n)), int(np.floor((1 - trim) * n)))
    H = [np.column_stack([X0, np.maximum(t - t[i] + 0.5, 0)]) for i in cand]
    P0 = X0 @ np.linalg.pinv(X0); PH = [h @ np.linalg.pinv(h) for h in H]
    def F_all(Y):                                   # Y (B, n)
        r0 = ((Y - Y @ P0.T) ** 2).sum(1)
        best = np.full(Y.shape[0], -np.inf); arg = np.zeros(Y.shape[0], int)
        for k, Ph in enumerate(PH):
            r1 = ((Y - Y @ Ph.T) ** 2).sum(1); F = (r0 - r1) / (r1 / (n - 3))
            upd = F > best; best[upd] = F[upd]; arg[upd] = k
        return best, arg
    F, a = F_all(y[None]); F, a = float(F[0]), int(a[0])
    lin = np.linalg.lstsq(X0, y, rcond=None)[0]; fit = X0 @ lin; r = y - fit
    ph = phi_bc(y); sig = float(np.std(r, ddof=2) * np.sqrt(max(1 - ph ** 2, 1e-6)))
    Fb, _ = F_all(fit[None] + _ar1_sim(n, ph, sig, B, np.random.default_rng(seed)))
    bh = np.linalg.lstsq(H[a], y, rcond=None)[0]
    return dict(supF=F, break_year=int(t[list(cand)[a]]), p=float((1 + np.sum(Fb >= F)) / (B + 1)),
                slope_before=float(bh[1]), slope_after=float(bh[1] + bh[2]))


def quad_ar1(y):
    """p of the quadratic term with AR(1) errors (GLSAR), the smooth-curvature test."""
    from statsmodels.regression.linear_model import GLSAR
    y = np.asarray(y, float); t = np.arange(y.size, dtype=float); t = t - t.mean()
    r = GLSAR(y, np.column_stack([np.ones_like(t), t, t ** 2]), rho=1).iterative_fit(maxiter=20)
    return float(r.params[2]), float(r.pvalues[2])


def fdr_bh(p, q=0.10):
    """Benjamini-Hochberg: boolean array of rejections (NaN never rejected)."""
    p = np.asarray(p, float); ok = np.isfinite(p)
    ps = np.sort(p[ok]); m = ps.size
    if m == 0:
        return np.zeros(p.shape, bool), 0.0
    thr = ps[ps <= q * np.arange(1, m + 1) / m]
    pc = thr.max() if thr.size else 0.0
    return ok & (p <= pc), float(pc)


if __name__ == "__main__":
    # self-test against pymannkendall where the definitions coincide
    import pymannkendall as pmk
    rng = np.random.default_rng(3)
    for k in range(200):
        n = rng.integers(20, 80)
        y = np.round(rng.normal(size=n).cumsum() * 0.3 + 0.02 * np.arange(n) + rng.normal(size=n), 1)
        o = pmk.original_test(y); h = pmk.hamed_rao_modification_test(y); s = pmk.sens_slope(y).slope
        assert abs(mk_s(y) - o.s) < 1e-9 and abs(mk_var(y) - o.var_s) < 1e-6, "MK S/var mismatch"
        assert abs(theil_sen(y) - s) < 1e-12, "Theil-Sen mismatch"
        assert abs(p_naive(y) - o.p) < 1e-10, "naive p mismatch"
        f = hr_factor(y, None, False)
        if f > 0:
            assert abs(p_hr(y, None, False) - h.p) < 1e-8, ("HR (pmk-equivalent) mismatch", p_hr(y, None, False), h.p)
    # size of the block-bootstrap MK test under an AR(1) null (should be close to 0.05)
    rej_bb = rej_naive = 0
    for k in range(300):
        e = np.zeros(76); x = rng.normal(size=76)
        for t in range(1, 76):
            e[t] = 0.6 * e[t - 1] + x[t]
        rej_bb += mk_blockboot(e, B=500, seed=k)[0] < 0.05
        rej_naive += p_naive(e) < 0.05
    print(f"self-test passed: MK/Theil-Sen/HR identical to pymannkendall; AR(1) phi=0.6 null rejection rate: "
          f"naive MK {rej_naive / 300:.2f}, block-bootstrap MK {rej_bb / 300:.2f} (see size_check.py for p_trend)")
