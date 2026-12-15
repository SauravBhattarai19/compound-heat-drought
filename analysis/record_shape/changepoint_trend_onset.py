"""B step 3: change points done properly (R1: "Pettitt always produces a change point").

The submitted Pettitt test looks for a shift in the MEDIAN; applied to a trending series it always
'finds' one (B §4-5: never better than a smooth-trend null). The records instead look like a trend
that switches on. We therefore model a TREND-ONSET change point:
  M_lin   y = a + b t + e
  M_hinge y = a + b t + c (t - tau)+ + e        (continuous; slope changes at tau)  <- trend onset
  M_step  y = a + d 1[t >= tau] + e             (level shift, no trend)            <- regime shift
  M_steptr y = a + b t + d 1[t >= tau] + e      (level shift on a common trend)
with AR(1) errors throughout. For each series:
  1. BIC of the four models (tau profiled; +1 parameter for tau) -> which kind of change, if any.
  2. Existence of a slope change: sup-F (hinge vs linear, tau searched over the central 70%) with a
     parametric bootstrap under linear trend + AR(1) noise (accounts for the search AND autocorrelation).
  3. tau uncertainty: (a) moving-block residual bootstrap (5-yr blocks, refit tau), 5-95% range;
     (b) Bayesian posterior over tau for the hinge model after Cochrane-Orcutt prewhitening
         (flat priors on coefficients, Jeffreys on sigma: p(tau|y) ~ |X'X|^-1/2 RSS^-(n-p)/2), MAP and 90% HPD-ish interval.
  4. Ordering heat vs drought vs compound: joint block bootstrap (same block draws for the three series),
     P(tau_heat < tau_drought) etc.
  5. Regions (44 AR6, ERA5 + CRU-P + CRU-full + GPCC-P): sup-F bootstrap p, BH-FDR (q=0.10), tau.
Outputs: record_shape/6_changepoint_landmean.csv, 6b_changepoint_order.csv, 6c_changepoint_regions.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from trend_acceleration_tests import sup_f, ar1_fit, ar1_noise, hinge_X
from statsmodels.regression.linear_model import OLS, GLSAR

SW = ROOT / "analysis_data" / "swap"; OB = ROOT / "analysis_data" / "obs1deg"
RNG = np.random.default_rng(20261104)
NB = 1000
TRIM = 0.15


def cands(t):
    n = len(t); return t[int(np.ceil(TRIM * n)):int(np.floor((1 - TRIM) * n))]


def design(kind, t, tau):
    one, lin = np.ones_like(t), t - t[0]
    if kind == "lin":
        return np.column_stack([one, lin])
    if kind == "hinge":
        return np.column_stack([one, lin, np.maximum(t - tau + 0.5, 0)])
    if kind == "step":
        return np.column_stack([one, (t >= tau).astype(float)])
    if kind == "steptr":
        return np.column_stack([one, lin, (t >= tau).astype(float)])


def bic_ar1(y, X):
    r = GLSAR(y, X, rho=1).iterative_fit(maxiter=20)
    return r.bic


def best_tau(y, t, kind):
    best = (np.inf, None)
    for tau in cands(t):
        rss = np.sum(OLS(y, design(kind, t, tau)).fit().resid ** 2)
        if rss < best[0]:
            best = (rss, tau)
    return best[1]


def posterior_tau(y, t):
    """Bayesian posterior of the hinge year after AR(1) prewhitening (Cochrane-Orcutt)."""
    tau0 = best_tau(y, t, "hinge")
    phi, _ = ar1_fit(OLS(y, design("hinge", t, tau0)).fit().resid)
    taus = cands(t); lp = []
    for tau in taus:
        X = design("hinge", t, tau)
        ys, Xs = y[1:] - phi * y[:-1], X[1:] - phi * X[:-1]
        res = OLS(ys, Xs).fit()
        n, p = Xs.shape
        lp.append(-0.5 * np.linalg.slogdet(Xs.T @ Xs)[1] - 0.5 * (n - p) * np.log(np.sum(res.resid ** 2)))
    lp = np.array(lp); post = np.exp(lp - lp.max()); post /= post.sum()
    cdf = np.cumsum(post)
    return dict(post_map=int(taus[np.argmax(post)]), post_q05=int(taus[np.searchsorted(cdf, 0.05)]),
                post_q95=int(taus[np.searchsorted(cdf, 0.95)]), post_P_before_1979=float(post[taus < 1979].sum()),
                post_P_1975_1990=float(post[(taus >= 1975) & (taus <= 1990)].sum()))


def block_idx(n, L=5):
    nb = int(np.ceil(n / L)); starts = RNG.integers(0, n - L + 1, nb)
    return np.concatenate([np.arange(s, s + L) for s in starts])[:n]


def analyse(y, t):
    rec = {}
    for kind in ("lin", "hinge", "step", "steptr"):
        tau = None if kind == "lin" else best_tau(y, t, kind)
        rec[f"bic_{kind}"] = bic_ar1(y, design(kind, t, tau)) + (0 if kind == "lin" else np.log(len(y)))
        if tau is not None:
            rec[f"tau_{kind}"] = int(tau)
    rec["best_model"] = min(("lin", "hinge", "step", "steptr"), key=lambda k: rec[f"bic_{k}"])
    F, tb = sup_f(y, t)
    lin = OLS(y, design("lin", t, None)).fit(); phi, sig = ar1_fit(lin.resid)
    Fb = np.array([sup_f(lin.fittedvalues + ar1_noise(len(y), phi, sig), t)[0] for _ in range(NB)])
    rec.update(supF=F, supF_p=(1 + (Fb >= F).sum()) / (NB + 1), tau_hinge_supF=int(tb))
    h = OLS(y, design("hinge", t, rec["tau_hinge"])).fit()
    rec.update(slope_before_dec=h.params[1] * 10, slope_after_dec=(h.params[1] + h.params[2]) * 10)
    rec.update(posterior_tau(y, t))
    return rec


def boot_taus(Y, t, B=NB):
    """Joint moving-block residual bootstrap of the hinge year for several series (dict name->y)."""
    fits = {k: OLS(y, design("hinge", t, best_tau(y, t, "hinge"))).fit() for k, y in Y.items()}
    out = {k: [] for k in Y}
    for _ in range(B):
        idx = block_idx(len(t))
        for k, f in fits.items():
            out[k].append(best_tau(f.fittedvalues + f.resid[idx], t, "hinge"))
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------ land-mean series
SER = {}
for lab, ex in [("ERA5", "era5_1950_2025"), ("CRU-P", "cruP_era5PET_1950_2025"), ("CRU-full", "cruP_cruPET_1950_2025"),
                ("GPCC-P", "gpccP_era5PET_1950_2020")]:
    d = pd.read_csv(SW / f"{ex}_series.csv", index_col=0)
    SER[lab] = {v: d[f"land|{v}|actual"] for v in ("compound", "drought")}
    SER[lab]["heat"] = d["land|heat|actual"]
ls = pd.read_csv(OB / "land_series.csv", index_col=0)
SER["1deg Berkeley x CRU (no ERA5)"] = {"compound": ls["bexcru|compound"].dropna(), "drought": ls["e5xcru|drought"].dropna(),
                                        "heat": ls["be|heat"].dropna()}
SER["1deg Berkeley x GPCC (no ERA5)"] = {"compound": ls["bexgpcc_cruPET|compound"].dropna(),
                                         "drought": ls["e5xgpcc_cruPET|drought"].dropna(), "heat": ls["be|heat"].dropna().loc[:2020]}
rows, orows = [], []
for lab, d in SER.items():
    for v, s in d.items():
        y, t = s.values.astype(float), s.index.values.astype(float)
        rows.append(dict(data=lab, var=v, years=f"{int(t[0])}-{int(t[-1])}", **analyse(y, t)))
        print("done", lab, v, flush=True)
    # joint ordering (common years)
    common = sorted(set(d["heat"].index) & set(d["drought"].index) & set(d["compound"].index))
    t = np.array(common, float)
    bt = boot_taus({v: d[v].loc[common].values.astype(float) for v in ("heat", "drought", "compound")}, t)
    orows.append(dict(data=lab, **{f"tau_{v}_q05": np.percentile(bt[v], 5) for v in bt},
                      **{f"tau_{v}_q50": np.median(bt[v]) for v in bt}, **{f"tau_{v}_q95": np.percentile(bt[v], 95) for v in bt},
                      P_heat_before_drought=float((bt["heat"] < bt["drought"]).mean()),
                      P_heat_before_compound=float((bt["heat"] < bt["compound"]).mean()),
                      P_compound_before_drought=float((bt["compound"] < bt["drought"]).mean()),
                      P_heat_le_drought=float((bt["heat"] <= bt["drought"]).mean())))
lm = pd.DataFrame(rows); lm.to_csv(HERE / "6_changepoint_landmean.csv", index=False)
od = pd.DataFrame(orows); od.to_csv(HERE / "6b_changepoint_order.csv", index=False)

# ------------------------------------------------------------------ regions
REGB = 400
regrows = []
for lab, ex in [("ERA5", "era5_1950_2025"), ("CRU-P", "cruP_era5PET_1950_2025"), ("CRU-full", "cruP_cruPET_1950_2025"),
                ("GPCC-P", "gpccP_era5PET_1950_2020")]:
    d = pd.read_csv(SW / f"{ex}_series.csv", index_col=0)
    regs = sorted({c.split("|")[0] for c in d.columns if c.endswith("|compound|actual")} -
                  {"land", "drylands", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid"})
    for g in regs:
        y = d[f"{g}|compound|actual"].values.astype(float); t = d.index.values.astype(float)
        if np.nanstd(y) == 0 or not np.isfinite(y).all():
            continue
        F, tb = sup_f(y, t)
        lin = OLS(y, design("lin", t, None)).fit(); phi, sig = ar1_fit(lin.resid)
        Fb = np.array([sup_f(lin.fittedvalues + ar1_noise(len(y), phi, sig), t)[0] for _ in range(REGB)])
        h = OLS(y, design("hinge", t, tb)).fit()
        regrows.append(dict(data=lab, region=g, tau=int(tb), supF_p=(1 + (Fb >= F).sum()) / (REGB + 1),
                            slope_before=h.params[1] * 10, slope_after=(h.params[1] + h.params[2]) * 10))
    print("regions done", lab, flush=True)
rg = pd.DataFrame(regrows)
for lab, sub in rg.groupby("data"):
    p = sub.supF_p.values; o = np.argsort(p); m = len(p)
    thr = p[o][p[o] <= 0.10 * np.arange(1, m + 1) / m]
    pc = thr.max() if thr.size else 0
    rg.loc[sub.index, "fdr_sig"] = sub.supF_p <= pc
rg.to_csv(HERE / "6c_changepoint_regions.csv", index=False)

pd.set_option("display.width", 260, "display.float_format", "{:.3g}".format, "display.max_rows", 200)
print(lm[["data", "var", "years", "best_model", "bic_lin", "bic_hinge", "bic_step", "bic_steptr", "tau_hinge", "tau_step",
          "supF_p", "slope_before_dec", "slope_after_dec", "post_map", "post_q05", "post_q95", "post_P_1975_1990"]].to_string(index=False))
print(od.to_string(index=False))
s = rg.groupby("data").agg(n=("region", "size"), n_fdr=("fdr_sig", "sum"), tau_median=("tau", "median"))
print(s.to_string())
piv = rg.pivot(index="region", columns="data", values="tau")
sig = rg.pivot(index="region", columns="data", values="fdr_sig")
print("regions significant in ERA5 and their tau across data sets:\n", piv[sig["ERA5"] == True].to_string())
