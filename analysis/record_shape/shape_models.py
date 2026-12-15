"""B step 4 (audit item 8; AUDIT_REPORT B3): what shape does the record have, and is a dated trend onset
identifiable? Adds the smooth alternatives that changepoint_trend_onset.py left out.

Models (all with AR(1) errors, GLSAR conditional likelihood, BIC; +1 parameter for a profiled break):
  linear; quadratic; cubic; hinge (continuous slope change at tau = "trend onset"); step (level shift);
  step + trend.
Reports BIC, BIC weights (approximate posterior model probabilities), the best model, the hinge tau with
its conditional posterior interval (from changepoint_trend_onset.posterior_tau, conditional on the hinge
model), the 1950/51-1978 and 1979-end OLS trends with the AR(1)-adjusted t test (statistics/robust_stats; was Theil-Sen), and
the sup-F slope-change test against linear + AR(1) (bias-corrected phi).
Series: land, drylands, humid and hyper-arid compound (and land drought / heat) for every long record:
ERA5, CRU-P, CRU-full, ERA5-pev (1950-2025), GPCC-P and ERA5 (1950-2020), the common-window W1 data sets
(1951-2020) and the 1-deg ERA5-free records (obs1deg W1, 1951-2020).
Output: record_shape/7_shape_models.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.regression.linear_model import GLSAR, OLS

HERE = Path(__file__).parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "statistics"))
import robust_stats as RS


def cands(t, trim=0.15):
    n = len(t); return t[int(np.ceil(trim * n)):int(np.floor((1 - trim) * n))]


def posterior_tau(y, t):
    """Posterior of the hinge year (copied from changepoint_trend_onset.py, which has no __main__ guard):
    AR(1) prewhitening with phi from the best-hinge residuals; flat priors on coefficients, Jeffreys on sigma;
    uniform prior over the candidate years. CONDITIONAL on the hinge model being true."""
    tau0 = best_tau(y, t, "hinge")
    r = OLS(y, design("hinge", t, tau0)).fit().resid; e = r - r.mean()
    phi = float(np.sum(e[1:] * e[:-1]) / np.sum(e[:-1] ** 2))
    taus = cands(t); lp = []
    for tau in taus:
        X = design("hinge", t, tau); ys, Xs = y[1:] - phi * y[:-1], X[1:] - phi * X[:-1]
        res = OLS(ys, Xs).fit(); n, p = Xs.shape
        lp.append(-0.5 * np.linalg.slogdet(Xs.T @ Xs)[1] - 0.5 * (n - p) * np.log(np.sum(res.resid ** 2)))
    lp = np.array(lp); post = np.exp(lp - lp.max()); post /= post.sum(); cdf = np.cumsum(post)
    return dict(post_map=int(taus[np.argmax(post)]), post_q05=int(taus[np.searchsorted(cdf, 0.05)]),
                post_q95=int(taus[np.searchsorted(cdf, 0.95)]))

DR = ROOT / "analysis_data"


def bic(y, X):
    return GLSAR(y, X, rho=1).iterative_fit(maxiter=20).bic


def best_tau(y, t, kind):
    out = (np.inf, None)
    for tau in cands(t):
        X = design(kind, t, tau); r = np.sum(OLS(y, X).fit().resid ** 2)
        if r < out[0]:
            out = (r, tau)
    return out[1]


def design(kind, t, tau=None):
    one, x = np.ones_like(t), (t - t.mean()) / t.std()
    return {"linear": lambda: np.column_stack([one, x]), "quadratic": lambda: np.column_stack([one, x, x ** 2]),
            "cubic": lambda: np.column_stack([one, x, x ** 2, x ** 3]),
            "hinge": lambda: np.column_stack([one, t - t[0], np.maximum(t - tau + 0.5, 0)]),
            "step": lambda: np.column_stack([one, (t >= tau).astype(float)]),
            "step+trend": lambda: np.column_stack([one, t - t[0], (t >= tau).astype(float)])}[kind]()


def analyse(y, t):
    n = len(y); rec = {}
    for kind in ("linear", "quadratic", "cubic", "hinge", "step", "step+trend"):
        tau = best_tau(y, t, kind) if kind in ("hinge", "step", "step+trend") else None
        rec[f"bic_{kind}"] = bic(y, design(kind, t, tau)) + (np.log(n) if tau is not None else 0)
        if tau is not None:
            rec[f"tau_{kind}"] = int(tau)
    b = np.array([rec[k] for k in rec if k.startswith("bic_")]); names = [k[4:] for k in rec if k.startswith("bic_")]
    wts = np.exp(-0.5 * (b - b.min())); wts /= wts.sum()
    rec.update({f"w_{nm}": w for nm, w in zip(names, wts)}); rec["best"] = names[int(np.argmin(b))]
    rec["dBIC_hinge_minus_quadratic"] = rec["bic_hinge"] - rec["bic_quadratic"]
    pt = posterior_tau(y, t); rec.update(hinge_post_map=pt["post_map"], hinge_post_q05=pt["post_q05"], hinge_post_q95=pt["post_q95"])
    sf = RS.supf_hinge(y, t, B=2000, seed=3); rec.update(supF_p=sf["p"], supF_tau=sf["break_year"])
    pre, post = t <= 1978, t >= 1979
    a = RS.ols_trend(y[pre]); c = RS.ols_trend(y[post])          # OLS with AR(1)-adjusted t (2026-12-02, R1.5)
    rec.update(tr_pre1979=a["slope"] * 10, p_pre1979=a["p"], tr_post1979=c["slope"] * 10, p_post1979=c["p"])
    return rec


S = {}
for lab, ex in [("ERA5", "era5_1950_2025"), ("CRU-P", "cruP_era5PET_1950_2025"), ("CRU-full", "cruP_cruPET_1950_2025"),
                ("ERA5-pev", "era5P_pevPET_1950_2025"), ("GPCC-P", "gpccP_era5PET_1950_2020"), ("ERA5 (to 2020)", "era5_1950_2020")]:
    d = pd.read_csv(DR / f"swap/{ex}_series.csv", index_col=0)
    for g in ("land", "drylands", "humid", "hyper-arid"):
        S[(f"{lab} [0.25]", g, "compound")] = d[f"{g}|compound|actual"]
    S[(f"{lab} [0.25]", "land", "drought")] = d["land|drought|actual"]
S[("ERA5 [0.25]", "land", "heat")] = d["land|heat|actual"]
o = pd.read_csv(DR / "same_window/obs1deg_W1_series.csv", index_col=0)
for c in o.columns:
    hd, g, v = c.split("|")
    if g in ("land", "drylands", "humid", "hyper-arid"):
        S[(f"{hd} [1deg W1]", g, v)] = o[c]
rows = []
for (lab, g, v), s in S.items():
    s = s.dropna(); y, t = s.values.astype(float), s.index.values.astype(float)
    rows.append(dict(data=lab, group=g, var=v, years=f"{int(t[0])}-{int(t[-1])}", **analyse(y, t)))
    print("done", lab, g, v, flush=True)
df = pd.DataFrame(rows); df.to_csv(HERE / "7_shape_models.csv", index=False)
pd.set_option("display.width", 260, "display.float_format", "{:.3g}".format, "display.max_rows", 200)
print(df[["data", "group", "var", "best", "w_linear", "w_quadratic", "w_cubic", "w_hinge", "w_step", "w_step+trend",
          "dBIC_hinge_minus_quadratic", "tau_hinge", "hinge_post_q05", "hinge_post_q95", "supF_p", "tr_pre1979", "p_pre1979", "tr_post1979", "p_post1979"]].to_string(index=False))
