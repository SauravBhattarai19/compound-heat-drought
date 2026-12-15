"""E step 2: climate modes beyond ENSO (R2 G3, L145-147, L1375-1398; R3.5).

Same trend-removal as the submitted ENSO analysis (chd.enso): every annual/seasonal compound count
and every index is expressed as an anomaly from its centred 21-yr running mean, so that secular
trends cannot masquerade as teleconnections.

Modes and indices (monthly, NOAA):
  ENSO  RONI (CPC; as submitted)          IOD  DMI (HadISST, PSL)       NAO  CPC standardised NAO
  SAM   CPC AAO (from 1979 only)          PDO  ERSST v5 PDO (NCEI)      AMO  Kaplan unsmoothed (PSL; ends 2022)
Seasons: DJF (labelled by Jan year), MAM, JJA, SON, and the calendar-year mean.

Analyses
 1. Sanity: reproduce the submitted ENSO land-mean statistics (DJF-RONI correlation of the annual anomaly).
 2. Per-pixel Pearson r between each mode's seasonal index and same-season compound-month anomalies
    (and annual anomaly vs annual / DJF index), two-sided t-test, Benjamini-Hochberg FDR at q = 0.10
    over land (Wilks 2016). Reports the cos-weighted land share with field-significant r.
 3. Per-pixel multiple regression of the annual anomaly on all six indices (SAM excluded: starts 1979)
    over 1951-2022: total R2 and each mode's partial R2 -> area share where each mode explains most.
 4. Land, aridity-class and AR6-region mean anomalies vs each mode (annual and seasonal).
 5. Trend leakage: subtract the regression-fitted contribution of all modes (coefficients fitted on the
    detrended anomalies, applied to the raw indices) from the raw land/regional annual series and
    recompute the OLS trend (Theil-Sen before 2026-12-02).
Outputs: analysis_data/modes/*.csv, modes_pixel.npz
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import enso, drylands, regions

IND = ROOT / "analysis_data" / "indices"
OUT = ROOT / "analysis_data" / "modes"; OUT.mkdir(exist_ok=True)
YEARS = np.arange(1950, 2026)
SEAS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


# ---------------------------------------------------------------- indices -> monthly pd.Series
def wide(path, skip, missing):
    rows = []
    for line in open(path).read().splitlines()[skip:]:
        p = line.split()
        if len(p) == 13 and p[0].isdigit():
            rows.append([int(p[0])] + [float(x) for x in p[1:]])
    df = pd.DataFrame(rows).set_index(0)
    s = df.stack()
    s.index = pd.to_datetime([f"{y}-{m:02d}-01" for y, m in s.index])
    return s.where(np.abs(s) < missing).astype(float)


def long(path):
    d = pd.read_csv(path, sep=r"\s+", header=None, names=["y", "m", "v"])
    return pd.Series(d.v.values, index=pd.to_datetime(dict(year=d.y, month=d.m, day=1)))


roni = enso.roni_monthly()                      # centre-month labelled 3-month means
roni.index = pd.to_datetime(roni.index)
idx = {"ENSO": roni,
       "IOD": wide(IND / "dmi_hadisst.txt", 1, 90),
       "NAO": long(IND / "nao_cpc.txt"),
       "SAM": long(IND / "aao_sam_cpc.txt"),
       "PDO": wide(IND / "pdo_ersst.txt", 2, 90),
       "AMO": wide(IND / "amo_psl.txt", 1, 90)}


def seasonal(s, season):
    """Season mean per year; DJF is labelled by the Jan-Feb year. For RONI (already 3-month means)
    use the centre month (Jan for DJF, Apr for MAM, Jul for JJA, Oct for SON)."""
    out = {}
    for y in YEARS:
        if s is roni:
            c = {"DJF": 1, "MAM": 4, "JJA": 7, "SON": 10, "ANN": None}[season]
            v = s.get(pd.Timestamp(y, c, 1), np.nan) if c else s[s.index.year == y].mean()
        elif season == "ANN":
            # 12 FINITE months required (fixed 2026-11-03, AUDIT_REPORT B6: AMO 2023 was a January-only mean)
            v = s[s.index.year == y].mean() if np.isfinite(s[s.index.year == y]).sum() == 12 else np.nan
        else:
            ms = SEAS[season]
            dates = [pd.Timestamp(y - 1 if (season == "DJF" and m == 12) else y, m, 1) for m in ms]
            vals = [s.get(d, np.nan) for d in dates]
            v = np.mean(vals) if np.all(np.isfinite(vals)) else np.nan
        out[y] = v
    return pd.Series(out)


def _ols(y):
    """OLS slope per year (trend leakage uses OLS since 2026-12-02, R1.5; the slopes are then exactly additive)."""
    y = np.asarray(y, float); t = np.arange(y.size, dtype=float)
    return float(np.polyfit(t, y, 1)[0])


def rm_anom(a):
    """Anomaly from the centred 21-yr running mean (chd.enso convention), axis 0 = years."""
    a = np.asarray(a, float)
    return a - enso._running_mean_years(a)


INDEX = {(m, s): seasonal(idx[m], s) for m in idx for s in ["ANN", "DJF", "MAM", "JJA", "SON"]}
IA = {k: pd.Series(rm_anom(v.values), index=YEARS).where(v.notna()) for k, v in INDEX.items()}

# ---------------------------------------------------------------- compound counts (land cells)
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
lat2 = np.repeat(E["lat"], E["lon"].size)[E["cell"]]
W = np.cos(np.deg2rad(lat2)); ai = E["ai"]; ar6 = E["ar6"]
CM = np.load(ROOT / "analysis_data/cache/compound_monthly_land.npz")["compound"]   # (912, N) bool
mon = pd.DatetimeIndex(E["time"])
N = CM.shape[1]


def counts(season):
    if season == "ANN":
        return CM.reshape(76, 12, N).sum(1).astype(np.float32)
    out = np.full((76, N), np.nan, np.float32)
    for i, y in enumerate(YEARS):
        ms = SEAS[season]
        rows = [np.flatnonzero((mon.year == (y - 1 if (season == "DJF" and m == 12) else y)) & (mon.month == m)) for m in ms]
        if all(r.size for r in rows):
            out[i] = CM[np.concatenate(rows)].sum(0)
    return out


CNT = {s: counts(s) for s in ["ANN", "DJF", "MAM", "JJA", "SON"]}
CA = {s: rm_anom(np.where(np.isfinite(v), v, np.nan)) for s, v in CNT.items()}
CA["DJF"][0] = np.nan                                       # DJF 1950 lacks Dec 1949


def pix_corr(x, Y):
    """Pearson r and two-sided p between series x (T,) and each column of Y (T, N); NaN-aware in x."""
    k = np.isfinite(x) & np.isfinite(Y).all(1)
    x, Y = x[k], Y[k]
    xz = (x - x.mean()) / x.std()
    Ys = Y.std(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = ((Y - Y.mean(0)) * xz[:, None]).mean(0) / Ys
    n = k.sum()
    t = r * np.sqrt((n - 2) / np.clip(1 - r ** 2, 1e-12, None))
    p = 2 * stats.t.sf(np.abs(t), n - 2)
    p[~np.isfinite(r)] = np.nan
    return r, p, n


def fdr_share(p, r, q=0.10):
    ok = np.isfinite(p)
    ps = np.sort(p[ok]); m = ps.size
    thr = ps[ps <= q * np.arange(1, m + 1) / m]
    pc = thr.max() if thr.size else 0.0
    sig = ok & (p <= pc)
    return float((W * sig).sum() / (W * ok).sum()), float((W * (sig & (r > 0))).sum() / (W * ok).sum()), pc


# ---------------------------------------------------------------- 1. ENSO sanity vs submitted
land_ann = CNT["ANN"] @ W / W.sum()
la = rm_anom(land_ann)
r0, p0 = stats.pearsonr(la, INDEX[("ENSO", "DJF")].values)
print(f"SANITY land annual anomaly vs DJF RONI: r={r0:.2f} p={p0:.1e} (submitted r=0.40, p<0.001)", flush=True)

# ---------------------------------------------------------------- 2. per-pixel correlations
rows, maps = [], {}
for m in idx:
    for s in ["ANN", "DJF", "MAM", "JJA", "SON"]:
        x = IA[(m, s)].values
        r, p, n = pix_corr(x, CA[s])
        sh, shpos, pc = fdr_share(p, r)
        maps[f"r_{m}_{s}"] = r.astype(np.float32)
        rows.append(dict(mode=m, season=s, n_years=int(n), land_share_fdr_sig=sh, share_sig_positive=shpos,
                         share_sig_negative=sh - shpos, p_crit=pc, median_abs_r=float(np.nanmedian(np.abs(r)))))
    # annual anomaly vs DJF index for the winter-peaking modes
    r, p, n = pix_corr(IA[(m, "DJF")].values, CA["ANN"])
    sh, shpos, pc = fdr_share(p, r)
    rows.append(dict(mode=m, season="ANN~DJFindex", n_years=int(n), land_share_fdr_sig=sh, share_sig_positive=shpos,
                     share_sig_negative=sh - shpos, p_crit=pc, median_abs_r=float(np.nanmedian(np.abs(r)))))
    print("corr done", m, flush=True)
pc_df = pd.DataFrame(rows)
pc_df.to_csv(OUT / "pixel_corr_fdr.csv", index=False)

# ---------------------------------------------------------------- 3. per-pixel multiple regression (1951-2022)
MODES6 = ["ENSO", "IOD", "NAO", "PDO", "AMO"]
ky = (YEARS >= 1951) & (YEARS <= 2022)
X = np.column_stack([IA[(m, "ANN" if m in ("PDO", "AMO", "IOD") else "DJF")].values for m in MODES6])
# IOD: SON is its peak season; use SON for IOD instead of ANN
X[:, MODES6.index("IOD")] = IA[("IOD", "SON")].values
X = X[ky]; Y = CA["ANN"][ky]
X = (X - X.mean(0)) / X.std(0)
Xc = np.column_stack([np.ones(len(X)), X])


def r2(Xm, Y):
    b, *_ = np.linalg.lstsq(Xm, Y, rcond=None)
    res = Y - Xm @ b
    return 1 - (res ** 2).sum(0) / ((Y - Y.mean(0)) ** 2).sum(0), b


R2full, Bfull = r2(Xc, Y)
rng = np.random.default_rng(1)
null_R2, null_part = [], []
for _ in range(200):                      # shuffle the years of the index matrix (destroys any link)
    Xp = Xc[rng.permutation(len(Xc))]
    R2p, _ = r2(Xp, Y)
    null_R2.append(float(np.nansum(W * R2p) / W.sum()))
null_R2 = np.array(null_R2)
part = {}
for j, m in enumerate(MODES6):
    keep = [0] + [i + 1 for i in range(len(MODES6)) if i != j]
    part[m] = R2full - r2(Xc[:, keep], Y)[0]
P = np.stack([part[m] for m in MODES6])
dom = np.argmax(P, 0)
reg_rows = [dict(stat="land_mean_R2_all_modes", value=float(np.nansum(W * R2full) / W.sum())),
            dict(stat="null_land_mean_R2_mean(perm200)", value=float(null_R2.mean())),
            dict(stat="null_land_mean_R2_p95(perm200)", value=float(np.percentile(null_R2, 95))),
            dict(stat="area_share_R2_above_pixel_null95", value=float((W * (R2full > np.percentile(r2(Xc[rng.permutation(len(Xc))], Y)[0], 95))).sum() / W.sum()))]
for j, m in enumerate(MODES6):
    reg_rows.append(dict(stat=f"area_share_dominant_{m}", value=float((W * (dom == j)).sum() / W.sum())))
    reg_rows.append(dict(stat=f"land_mean_partialR2_{m}", value=float(np.nansum(W * P[j]) / W.sum())))
pd.DataFrame(reg_rows).to_csv(OUT / "pixel_regression.csv", index=False)
np.savez_compressed(OUT / "modes_pixel.npz", R2full=R2full.astype(np.float32), partial=P.astype(np.float32),
                    modes=np.array(MODES6), dominant=dom.astype(np.int8), **maps)

# ---------------------------------------------------------------- 4/5. aggregates and trend leakage
CL = {lab: (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1]) for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
CL["drylands"] = ai < 0.65; CL["land"] = np.ones(N, bool)
tab = regions.ar6_region_table()
for _, t in tab.iterrows():
    msk = ar6 == t.region_index
    if msk.sum() > 200:
        CL[t.abbrev] = msk
agg, leak = [], []
Xraw = np.column_stack([INDEX[(m, "SON" if m == "IOD" else ("ANN" if m in ("PDO", "AMO") else "DJF"))].values for m in MODES6])
for g, msk in CL.items():
    w = W * msk
    for s in ["ANN", "DJF", "MAM", "JJA", "SON"]:
        y = rm_anom(np.nan_to_num(CNT[s]) @ w / w.sum())
        if s == "DJF":
            y[0] = np.nan
        for m in idx:
            x = IA[(m, s)].values
            k = np.isfinite(x) & np.isfinite(y)
            r, p = stats.pearsonr(x[k], y[k])
            # Bretherton et al. (1999) effective sample size for two autocorrelated series
            a1 = np.corrcoef(x[k][:-1], x[k][1:])[0, 1]; a2 = np.corrcoef(y[k][:-1], y[k][1:])[0, 1]
            neff = max(3.0, k.sum() * (1 - a1 * a2) / (1 + a1 * a2))
            tt = r * np.sqrt((neff - 2) / max(1 - r ** 2, 1e-12))
            agg.append(dict(group=g, season=s, mode=m, r=r, p=p, n=int(k.sum()), lag1_index=a1, lag1_series=a2,
                            n_eff=neff, p_eff=2 * stats.t.sf(abs(tt), neff - 2)))
    # trend leakage (annual): fit on detrended anomalies 1951-2022, apply to raw indices
    yraw = CNT["ANN"] @ w / w.sum()
    ya = rm_anom(yraw)
    Xa = np.column_stack([IA[(m, "SON" if m == "IOD" else ("ANN" if m in ("PDO", "AMO") else "DJF"))].values for m in MODES6])
    k = ky & np.isfinite(Xa).all(1)
    b, *_ = np.linalg.lstsq(np.column_stack([np.ones(k.sum()), Xa[k]]), ya[k], rcond=None)
    adj = yraw[k] - Xraw[k] @ b[1:]
    yy = YEARS[k]
    leak.append(dict(group=g, trend_raw=_ols(yraw[k]) * 10, trend_modes_removed=_ols(adj) * 10,
                     trend79_raw=_ols(yraw[k][yy >= 1979]) * 10,
                     trend79_modes_removed=_ols(adj[yy >= 1979]) * 10,
                     R2_modes=1 - np.var(ya[k] - np.column_stack([np.ones(k.sum()), Xa[k]]) @ b) / np.var(ya[k]),
                     **{f"beta_{m}": b[i + 1] for i, m in enumerate(MODES6)},
                     **{f"leak79_{m}": b[i + 1] * _ols(Xraw[k][yy >= 1979, i]) * 10 for i, m in enumerate(MODES6)}))
ag = pd.DataFrame(agg); ag.to_csv(OUT / "aggregate_corr.csv", index=False)
lk = pd.DataFrame(leak); lk.to_csv(OUT / "trend_leakage.csv", index=False)

pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_rows", 200)
print("\n=== per-pixel correlation, FDR q=0.10: cos-weighted land share significant\n",
      pc_df.pivot(index="mode", columns="season", values="land_share_fdr_sig").to_string())
print("\n=== per-pixel regression (1951-2022, ENSO DJF, IOD SON, NAO DJF, PDO ANN, AMO ANN)\n", pd.DataFrame(reg_rows).to_string(index=False))
print("\n=== land / aridity annual-anomaly correlation with each mode (ANN anomaly vs season index shown)")
print(ag[(ag.group.isin(["land", "drylands", "humid"])) & (ag.season == "ANN")].pivot(index="mode", columns="group", values="r").to_string())
best = ag[~ag.group.isin(["land", "drylands", "humid", "hyper-arid", "arid", "semi-arid", "dry sub-humid"])]
best = best.loc[best.groupby("group").r.apply(lambda s: s.abs().idxmax())].sort_values("r", key=np.abs, ascending=False)
print("\n=== strongest mode-season per AR6 region (seasonal anomaly vs same-season index)\n", best.head(25).to_string(index=False))
print("\n=== trend leakage\n", lk[lk.group.isin(["land", "drylands", "humid", "hyper-arid"]) | lk.group.isin(["WAF", "CAF", "NEAF", "SEAF", "SAS", "MED", "EAU", "NAU", "SAU"])][
    ["group", "trend_raw", "trend_modes_removed", "trend79_raw", "trend79_modes_removed", "R2_modes"] + [f"leak79_{m}" for m in MODES6]].to_string(index=False))
print("\n=== land/drylands/humid annual anomaly vs modes with effective-n p (Bretherton 1999)\n",
      ag[(ag.group.isin(["land", "drylands", "humid"])) & (ag.season.isin(["ANN", "DJF"]))][["group", "season", "mode", "r", "p", "n_eff", "p_eff", "lag1_index", "lag1_series"]].to_string(index=False))

# ---------------------------------------------------------------- 6. lead relationship (R3.5): SON index of year y-1
# vs compound-month anomalies in the following DJF (labelled y) and MAM (y). This is a lagged association,
# NOT forecast skill (no hindcast, no forecast system); it only shows whether a preceding state carries information.
lead = []
for m in ["ENSO", "IOD"]:
    x_son = IA[(m, "SON")].values                       # year y-1 SON
    for s in ["DJF", "MAM"]:
        for g, msk in CL.items():
            w = W * msk
            y = rm_anom(np.nan_to_num(CNT[s]) @ w / w.sum())
            if s == "DJF":
                y[0] = np.nan
            xs, ys = x_son[:-1], y[1:]                    # SON(y-1) -> season(y)
            k = np.isfinite(xs) & np.isfinite(ys)
            r, p = stats.pearsonr(xs[k], ys[k])
            lead.append(dict(mode=m, predictor="SON(y-1)", target=s, group=g, r=r, p=p, n=int(k.sum())))
        r_, p_, n_ = pix_corr(np.r_[np.nan, x_son[:-1]], CA[s])
        sh, shpos, pc = fdr_share(p_, r_)
        lead.append(dict(mode=m, predictor="SON(y-1)", target=s, group="pixels_FDR_share", r=sh, p=pc, n=int(n_)))
ld = pd.DataFrame(lead); ld.to_csv(OUT / "lead_corr.csv", index=False)
print("\n=== lead association: SON index (year y-1) -> compound anomaly in following DJF / MAM (|r| top regions)")
print(ld[ld.group.isin(["land", "pixels_FDR_share"])].to_string(index=False))
top = ld[~ld.group.isin(["land", "drylands", "humid", "pixels_FDR_share", "hyper-arid", "arid", "semi-arid", "dry sub-humid"]) & (ld.p < 0.01)]
print(top.sort_values("r", key=np.abs, ascending=False).head(15).to_string(index=False))
