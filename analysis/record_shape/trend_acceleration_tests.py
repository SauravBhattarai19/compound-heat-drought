"""R1 statistics battery (answers R1 on Theil-Sen vs OLS, acceleration/Newey-West, Pettitt).

Input: the cached annual area-weighted series used for the submitted figures
(figures/manuscript/nature/cache/series.csv; land = non-Antarctic land mean).
Output: tables in this folder (printed + CSV). Nothing in the manuscript is changed here.

Tests
 1. Full-record linear trend: Theil-Sen + Hamed-Rao (submitted) vs OLS with HAC (Newey-West,
    automatic lag) and OLS with AR(1) errors (GLSAR); residual normality/skew.
 2. Shape of the full record: linear vs quadratic vs continuous hinge (break year estimated),
    all with AR(1) errors, compared by BIC.
 3. Acceleration within 1979-2025:
    a. submitted test (hinge fixed at 2002, NW lag 5) and its sensitivity to lag 0..8;
    b. same hinge with AR(1) (GLSAR) errors;
    c. break year NOT fixed: sup-F over all hinge years (15% trimming), p-value from a
       parametric bootstrap under the null "linear trend + AR(1) noise" (accounts for both the
       break search and autocorrelation);
    d. quadratic term with AR(1) errors.
 4. Pettitt: is there a step beyond a smooth trend? Pettitt statistic on the series vs a null of
    "linear trend + AR(1) noise" (parametric bootstrap) and vs "LOWESS + AR(1)" -- a trend alone
    always yields a Pettitt 'break', so the relevant null is a trend, not white noise.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk
from scipy import stats
from types import SimpleNamespace
from statsmodels.regression.linear_model import OLS
from statsmodels.tools.tools import add_constant
sm = SimpleNamespace(OLS=OLS, add_constant=add_constant)  # statsmodels.api import is broken here
from statsmodels.regression.linear_model import GLSAR

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
S = pd.read_csv(ROOT / "figures/manuscript/nature/cache/series.csv", index_col=0)
YEARS = S.index.values.astype(float)
RNG = np.random.default_rng(20261103)
NBOOT = 2000
SERIES = ["land|compound", "land|heat", "land|drought",
          "drylands|compound", "humid|compound", "hyper-arid|compound"]


def nw_lag(n):
    """Newey-West (1994) automatic lag: floor(4 (n/100)^(2/9))."""
    return int(np.floor(4 * (n / 100) ** (2 / 9)))


def ols_hac(y, X, lag):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lag})


def glsar(y, X):
    r = GLSAR(y, X, rho=1).iterative_fit(maxiter=20)
    return r, float(r.model.rho[0])


def ar1_fit(resid):
    e = resid - resid.mean()
    phi = float(np.sum(e[1:] * e[:-1]) / np.sum(e[:-1] ** 2))
    sig = float(np.std(e[1:] - phi * e[:-1], ddof=1))
    return phi, sig


def ar1_noise(n, phi, sig):
    x = np.empty(n)
    x[0] = RNG.normal(0, sig / np.sqrt(max(1 - phi ** 2, 1e-6)))
    for i in range(1, n):
        x[i] = phi * x[i - 1] + RNG.normal(0, sig)
    return x


def hinge_X(t, tb):
    return np.column_stack([np.ones_like(t), t - t[0], np.maximum(t - tb, 0)])


def bic_ar1(y, X):
    r, rho = glsar(y, X)
    k = X.shape[1] + 2  # + rho + sigma
    return r.bic if hasattr(r, "bic") else np.nan, r, rho


def sup_f(y, t, trim=0.15):
    """Max F of a continuous hinge vs a straight line over candidate break years."""
    n = len(y)
    X0 = np.column_stack([np.ones(n), t - t[0]])
    rss0 = np.sum(sm.OLS(y, X0).fit().resid ** 2)
    lo, hi = int(np.ceil(trim * n)), int(np.floor((1 - trim) * n))
    best = (-np.inf, None)
    for i in range(lo, hi):
        tb = t[i] - 0.5
        rss1 = np.sum(sm.OLS(y, hinge_X(t, tb)).fit().resid ** 2)
        F = (rss0 - rss1) / (rss1 / (n - 3))
        if F > best[0]:
            best = (F, tb + 0.5)
    return best


def pettitt_K(y):
    n = len(y)
    s = np.sign(y[:, None] - y[None, :])
    U = np.array([s[:k + 1, k + 1:].sum() for k in range(n - 1)])
    k = int(np.argmax(np.abs(U)))
    return float(np.abs(U[k])), k


def lowess(y, t, frac=0.5):
    from statsmodels.nonparametric.smoothers_lowess import lowess as lw
    return lw(y, t, frac=frac, return_sorted=False)


def main():
    rows_full, rows_shape, rows_acc, rows_lag, rows_pet = [], [], [], [], []
    for name in SERIES:
        y = S[name].values.astype(float)
        t = YEARS
        n = len(y)
        X = sm.add_constant(t - t[0])
        # ---------------- 1. full-record linear trend --------------------------------------
        ts = pmk.sens_slope(y).slope * 10
        hr = pmk.hamed_rao_modification_test(y)
        o = ols_hac(y, X, nw_lag(n))
        g, rho = glsar(y, X)
        res = sm.OLS(y, X).fit().resid
        rows_full.append(dict(
            series=name, n=n, theilsen_dec=ts, hamedrao_p=hr.p,
            ols_dec=o.params[1] * 10, ols_hac_lag=nw_lag(n), ols_hac_p=o.pvalues[1],
            ols_hac_ci=f"[{o.conf_int()[1][0]*10:.3f}, {o.conf_int()[1][1]*10:.3f}]",
            glsar_dec=g.params[1] * 10, glsar_p=g.pvalues[1], glsar_rho=rho,
            resid_skew=stats.skew(res), resid_shapiro_p=stats.shapiro(res).pvalue))
        # ---------------- 2. shape of the full record -----------------------------------------
        Xq = np.column_stack([np.ones(n), t - t.mean(), (t - t.mean()) ** 2])
        gl, _ = glsar(y, X)
        gq, _ = glsar(y, Xq)
        F, tb = sup_f(y, t)
        gh, _ = glsar(y, hinge_X(t, tb - 0.5))
        rows_shape.append(dict(series=name, bic_linear=gl.bic, bic_quadratic=gq.bic,
                               bic_hinge=gh.bic + np.log(n),  # +1 parameter for the estimated break
                               hinge_year=tb, quad_p_ar1=gq.pvalues[2]))
        # ---------------- 3. acceleration within 1979-2025 -----------------------------------
        k = t >= 1979
        yk, tk = y[k], t[k]
        nk = len(yk)
        Xh = hinge_X(tk, 2001.5)
        for lag in range(0, 9):
            r = ols_hac(yk, Xh, lag) if lag > 0 else sm.OLS(yk, Xh).fit()
            rows_lag.append(dict(series=name, lag=lag, slope_change_dec=r.params[2] * 10, p=r.pvalues[2]))
        r5 = ols_hac(yk, Xh, 5)
        ra = ols_hac(yk, Xh, nw_lag(nk))
        gh2, rho2 = glsar(yk, Xh)
        # sup-F with parametric bootstrap under linear + AR(1)
        F_obs, tb_obs = sup_f(yk, tk)
        lin = sm.OLS(yk, sm.add_constant(tk - tk[0])).fit()
        phi, sig = ar1_fit(lin.resid)
        Fb = np.array([sup_f(lin.fittedvalues + ar1_noise(nk, phi, sig), tk)[0] for _ in range(NBOOT)])
        p_supF = (1 + np.sum(Fb >= F_obs)) / (NBOOT + 1)
        # same bootstrap but fixed break at 2002 (isolates the autocorrelation issue from break search)
        def f_fixed(yy):
            rss0 = np.sum(sm.OLS(yy, sm.add_constant(tk - tk[0])).fit().resid ** 2)
            rss1 = np.sum(sm.OLS(yy, Xh).fit().resid ** 2)
            return (rss0 - rss1) / (rss1 / (nk - 3))
        F2002 = f_fixed(yk)
        Fb2 = np.array([f_fixed(lin.fittedvalues + ar1_noise(nk, phi, sig)) for _ in range(NBOOT)])
        p_2002_boot = (1 + np.sum(Fb2 >= F2002)) / (NBOOT + 1)
        Xq2 = np.column_stack([np.ones(nk), tk - tk.mean(), (tk - tk.mean()) ** 2])
        gq2, _ = glsar(yk, Xq2)
        # segment slopes from the continuous hinge model (what the test actually compares)
        b1 = r5.params[1] * 10
        b2 = (r5.params[1] + r5.params[2]) * 10
        ts1 = pmk.sens_slope(yk[tk <= 2001]).slope * 10
        ts2 = pmk.sens_slope(yk[tk >= 2002]).slope * 10
        rows_acc.append(dict(
            series=name, theilsen_79_01=ts1, theilsen_02_25=ts2,
            hinge_slope_79_01=b1, hinge_slope_02_25=b2,
            p_submitted_NW5=r5.pvalues[2], p_NWauto=ra.pvalues[2], nw_auto_lag=nw_lag(nk),
            p_hinge_AR1=gh2.pvalues[2], ar1_rho=rho2, ar1_phi_linresid=phi,
            p_fixed2002_boot=p_2002_boot, supF_break=tb_obs, p_supF_boot=p_supF,
            p_quadratic_AR1=gq2.pvalues[2], quad_coef=gq2.params[2]))
        # ---------------- 4. Pettitt vs trend nulls ------------------------------------------
        K_obs, kk = pettitt_K(y)
        p_white = 2 * np.exp(-6 * K_obs ** 2 / (n ** 3 + n ** 2))
        Kb_lin = np.array([pettitt_K(sm.OLS(y, X).fit().fittedvalues + ar1_noise(n, *ar1_fit(res)))[0]
                           for _ in range(NBOOT)])
        lw = lowess(y, t)
        phi_l, sig_l = ar1_fit(y - lw)
        Kb_low = np.array([pettitt_K(lw + ar1_noise(n, phi_l, sig_l))[0] for _ in range(NBOOT)])
        rows_pet.append(dict(series=name, pettitt_year=int(t[kk + 1]), p_classic=min(p_white, 1),
                             p_vs_linear_AR1=(1 + np.sum(Kb_lin >= K_obs)) / (NBOOT + 1),
                             frac_lowess_null_ge_obs=(1 + np.sum(Kb_low >= K_obs)) / (NBOOT + 1)))
        print("done", name, flush=True)

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4g}".format)
    for nm, rows in [("1_full_record_trend", rows_full), ("2_record_shape", rows_shape),
                     ("3_acceleration_1979_2025", rows_acc), ("3a_nw_lag_sensitivity", rows_lag),
                     ("4_pettitt_vs_trend_null", rows_pet)]:
        df = pd.DataFrame(rows)
        df.to_csv(HERE / f"{nm}.csv", index=False)
        print(f"\n=== {nm}\n", df.to_string(index=False) if nm != "3a_nw_lag_sensitivity"
              else df.pivot(index="lag", columns="series", values="p").to_string())


if __name__ == "__main__":
    main()
