"""F step 4 (2026-11-16; R3.4 South Asia, and the humidity term of O): is ERA5's rise in near-surface humidity
real? Test against HadISDH.land 4.6.1.2024f (Willett et al. 2014), the homogenised station humidity record.

Why: ERA5's FAO-56 ET0 over South Asia (SAS) falls since 1979, carried by rising vapour pressure (O, F:
humidity -22.4 of -22.8 mm/yr per decade). That fall produces ERA5's SAS drought decline and the flat SAS
compound record. CRU TS vap rises about a quarter as fast (F step 3), but CRU vap is partly synthesised from
temperature where stations are sparse. HadISDH is built from sub-daily station reports (HadISD/ISD) and is
homogenised (instrument and site changes removed). It is NOT independent raw data: ERA5's 2 m dewpoint comes from a
screen-level analysis of largely the same SYNOP reports. So agreement means ERA5's humidity trend is consistent with
homogenised stations; disagreement points to inhomogeneity or model drift in ERA5.

Part 1, like-for-like comparison (1979-2024, HadISDH's homogenised span):
  - footprint: HadISDH 5x5 deg boxes. ERA5 = the 0.5-deg land subsample cached by O (l1_*.npy, daily), averaged
    over all its land cells in the box (cos-lat weights); CRU TS 4.10 = all its land cells in the box.
  - months: ERA5 and CRU are masked to the box-months where HadISDH has data; boxes must have >= 80% of months in
    1979-2024 and >= 50% in each of 1979-1988 and 2015-2024 (fixed box set, no composition drift).
  - anomalies: each data set relative to its own 1991-2020 calendar-month box climatology (HadISDH: its anomalies).
  - variables: vapour pressure e (ERA5 ea, CRU vap, HadISDH e; hPa), specific humidity q (ERA5 from ea and ps;
    HadISDH q; g/kg), temperature T (ERA5 (Tmax+Tmin)/2, CRU tmp, HadISDH T; a check on the footprint matching).
  - units: boxes with >= 50% of their land weight in the unit (SAS, NWIP = 23-35N 66-78E as in F, all AR6
    regions, aridity classes, drylands, humid, land), weighted by the unit's land weight in the box.
  - statistics: Theil-Sen trend 1979-2024 with the size-correct AR(1) MK p and Sen CI (statistics/robust_stats); the
    ERA5-minus-HadISDH difference series is tested the same way (the cleanest test of a relative drift).
Part 2, what a station-consistent humidity trend does to SAS drought and compound months:
  ET0 is linear in ea here (ea enters only via max(es - ea, 0); net longwave uses ERA5 downwelling longwave), so
  PET_f = PET_lf_humidity + f * (PET_actual - PET_lf_humidity), from O's monthly_pet_cf.npz, is ERA5 PET with the
  low-frequency humidity change scaled by f (f = 1 is ERA5, f = 0 removes it). f = HadISDH/ERA5 trend ratio on the
  SAS footprint (range from the CI of the difference-series trend), and the CRU ratio for comparison. SPEI-1 through
  the GLO fit to the ACTUAL D, as in O and the submitted counterfactual; heat = the submitted ERA5 heatwave months.
  TEST: f = 1 and f = 0 must reproduce O's SAS 'actual' and 'lf_humidity' rows.
Outputs (analysis_data/south_asia/): hadisdh_compare_units.csv, hadisdh_compare_series.csv,
  hadisdh_compare_boxes.csv, sas_humidity_scaled_cf.csv.
Run from the repo root: python3 -P analysis/south_asia/hadisdh_humidity.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy import sparse
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "analysis/statistics"))
import robust_stats as RS
import config as C
from chd import regions, drylands, spei as S

DR = ROOT / "analysis_data"; HD = DR / "hadisdh_4.6.1"; OD = DR / "et0_drivers"; OUT = DR / "south_asia"
Y0, Y1 = 1979, 2024                     # HadISDH 4.6.1.2024f ends in Dec 2024
HY0 = 1973                              # HadISDH start
E = np.load(DR / "cache/era5_land.npz")
SUB = np.load(OD / "l1_sub_index.npy")
cells = E["cell"][SUB]; lat = E["lat"][cells // 1440]; lon = E["lon"][cells % 1440]
wc = np.cos(np.deg2rad(lat)); N = SUB.size
ai = E["ai"][SUB]; ar6 = E["ar6"][SUB]
box = np.clip(np.floor((lat + 90) / 5).astype(int), 0, 35) * 72 + np.clip(np.floor((lon + 180) / 5).astype(int), 0, 71)
ub, binv = np.unique(box, return_inverse=True); NB = ub.size
B_lat = -87.5 + 5 * (ub // 72); B_lon = -177.5 + 5 * (ub % 72)
Wbox = np.bincount(binv, weights=wc, minlength=NB)                       # land weight per box
M = sparse.csr_matrix((wc / Wbox[binv], (binv, np.arange(N))), shape=(NB, N))   # box-mean operator


def hadisdh(var):
    d = xr.open_dataset(HD / f"HadISDH.land{var}.4.6.1.2024f_FLATgridHOM5by5_anoms9120.nc")
    assert np.allclose(d.latitude.values, np.arange(-87.5, 90, 5)) and np.allclose(d.longitude.values, np.arange(-177.5, 180, 5))
    t = pd.DatetimeIndex(d.time.values); assert t[0].year == HY0 and t[-1].year == Y1 and t.size == 12 * (Y1 - HY0 + 1)
    fix = lambda a: np.where(np.abs(a) > 1e20, np.nan, a).reshape(a.shape[0], -1)[:, ub]
    pre = next(k[:-6] for k in d.data_vars if k.lower() == f"{var.lower()}_anoms")      # T file uses t_anoms
    out = dict(anom=fix(d[f"{pre}_anoms"].values), clim=fix(d[f"{pre}_clims"].values))
    if "actual_n_stations" in d:
        out["nst"] = fix(d["actual_n_stations"].values)
    return out


def cru_boxes(v):
    """CRU TS 4.10 box means over its land cells, Jan 1973 - Dec 2024 -> (624, NB)."""
    d = xr.open_dataset(DR / f"cru_ts4.10/cru_ts4.10.1901.2025.{v}.dat.nc").sel(time=slice(f"{HY0}-01-01", f"{Y1}-12-31"))
    la, lo = d.lat.values, d.lon.values
    assert la[0] < la[-1] and la.size == 360 and lo.size == 720
    x = d[v].values.astype(np.float64)                                   # (624, 360, 720)
    w = np.cos(np.deg2rad(la))[None, :, None] * np.isfinite(x)
    x = np.nan_to_num(x)
    num = (x * w).reshape(x.shape[0], 36, 10, 72, 10).sum((2, 4)); den = w.reshape(x.shape[0], 36, 10, 72, 10).sum((2, 4))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (num / den).reshape(x.shape[0], -1)[:, ub]


def era5_boxes():
    """ERA5 monthly box means 1973-2024 of e (hPa), q (g/kg), T (degC) from O's daily 0.5-deg land subsample."""
    times = pd.DatetimeIndex(np.load(OD / "l1_times.npy").astype("datetime64[ns]"))
    keep = (times.year >= HY0) & (times.year <= Y1)
    ym = (times.year[keep] * 12 + times.month[keep] - 1).values
    starts = np.r_[0, np.flatnonzero(np.diff(ym)) + 1]; cnt = np.diff(np.r_[starts, ym.size])
    i0 = np.flatnonzero(keep)[0]; i1 = np.flatnonzero(keep)[-1] + 1
    F = {v: np.load(OD / f"l1_{v}.npy", mmap_mode="r") for v in ("ea", "ps", "tasmax", "tasmin")}
    out = {k: np.zeros((starts.size, N), np.float64) for k in ("e", "q", "T")}
    for c0 in range(0, N, 8000):
        c1 = min(N, c0 + 8000)
        ea = np.asarray(F["ea"][i0:i1, c0:c1], np.float64); ps = np.asarray(F["ps"][i0:i1, c0:c1], np.float64)
        T = (np.asarray(F["tasmax"][i0:i1, c0:c1], np.float64) + np.asarray(F["tasmin"][i0:i1, c0:c1], np.float64)) / 2
        for k, a in (("e", ea * 10.0), ("q", 622.0 * ea / (ps - 0.378 * ea)), ("T", T)):    # ea, ps in kPa
            out[k][:, c0:c1] = np.add.reduceat(a, starts, axis=0) / cnt[:, None]
    return {k: (M @ v.T).T for k, v in out.items()}                     # (624, NB)


def anomalies(x, years):
    """Anomaly vs the 1991-2020 calendar-month mean of each box. x (n_months, NB); years = one entry per YEAR."""
    assert x.shape[0] == 12 * years.size
    x = x.reshape(-1, 12, x.shape[1]); k = (years >= 1991) & (years <= 2020)
    return (x - np.nanmean(x[k], axis=0)[None]).reshape(-1, x.shape[2]), np.nanmean(x[k], axis=0)


def units():
    U = {"land": np.ones(N, bool), "drylands": ai < 0.65, "humid": ai >= 0.65,
         "NWIP": (lat >= 23) & (lat <= 35) & (lon >= 66) & (lon <= 78)}
    for i, lab in enumerate(drylands.AI_CLASS_LABELS):
        U[lab] = (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
    for ri, ab in zip(*regions.ar6_region_table()[["region_index", "abbrev"]].values.T):
        if (ar6 == ri).sum() >= 20:
            U[ab] = ar6 == ri
    return U


def trend_row(y):
    t = RS.trend_tests(y, bb=False); lo, hi = RS.ts_ci_ar1(y)
    return dict(tr=t["ts"] * 10, tr_lo=lo * 10, tr_hi=hi * 10, p=t["p_trend"])


def main():
    hyrs = np.repeat(np.arange(HY0, Y1 + 1), 12); yrs = np.arange(HY0, Y1 + 1)
    print("loading", flush=True)
    H = {v: hadisdh(v) for v in ("e", "q", "T")}
    ERA = era5_boxes()
    CRU = {"e": cru_boxes("vap"), "T": cru_boxes("tmp")}
    print("loaded", flush=True)
    win = (hyrs >= Y0) & (hyrs <= Y1)
    avail = np.isfinite(H["e"]["anom"])                                 # box-months with HadISDH vapour pressure
    frac = avail[win].mean(0)
    early = avail[(hyrs >= Y0) & (hyrs <= 1988)].mean(0); late = avail[(hyrs >= 2015) & (hyrs <= Y1)].mean(0)
    ok_box = (frac >= 0.8) & (early >= 0.5) & (late >= 0.5)
    print(f"boxes with land sample: {NB}; with HadISDH e meeting completeness: {ok_box.sum()}", flush=True)
    ser, rows, brows = [], [], []
    U = units()
    for var in ("e", "q", "T"):
        mask = np.isfinite(H[var]["anom"]) & avail & ok_box[None]
        ea_, ec_ = anomalies(ERA[var], yrs)
        D = {"HadISDH": H[var]["anom"], "ERA5": ea_}
        clim = {"HadISDH": H[var]["clim"], "ERA5": ec_}
        if var in CRU:
            D["CRU"], clim["CRU"] = anomalies(CRU[var], yrs)
            mask &= np.isfinite(D["CRU"])
        for u, m in U.items():
            wu = np.bincount(binv, weights=wc * m, minlength=NB)
            sel = ok_box & (wu / Wbox >= 0.5)
            if sel.sum() == 0:
                continue
            wts = np.where(sel, wu, 0.0)
            ww = mask * wts[None]                                       # (624, NB)
            den = ww.sum(1)
            ann = {}
            for ds, A in D.items():
                with np.errstate(invalid="ignore", divide="ignore"):
                    mon = np.where(den > 0, (np.nan_to_num(A) * ww).sum(1) / den, np.nan)
                a = mon.reshape(-1, 12); n_ok = np.isfinite(a).sum(1)
                ann[ds] = np.where(n_ok >= 9, np.nanmean(a, 1), np.nan)
                cb = np.nanmean(clim[ds], 0); okc = np.isfinite(cb) & (wts > 0)          # a few boxes lack a climatology
                cm = float((cb[okc] * wts[okc]).sum() / wts[okc].sum()) if var != "T" else np.nan
                for y_, v_ in zip(yrs, ann[ds]):
                    ser.append(dict(unit=u, var=var, data=ds, year=y_, anom=v_))
                k = (yrs >= Y0) & (yrs <= Y1) & np.isfinite(ann[ds])
                r = trend_row(ann[ds][k])
                r.update(unit=u, var=var, data=ds, n_boxes=int(sel.sum()), n_years=int(k.sum()), clim_mean=cm,
                         pct_per_dec=100 * r["tr"] / cm if np.isfinite(cm) else np.nan)
                if ds == "HadISDH" and var == "e":
                    st = H["e"]["nst"]
                    r["stations_1980s"] = float(np.nansum(st[(hyrs >= 1979) & (hyrs <= 1988)][:, sel], 1).mean())
                    r["stations_2010s"] = float(np.nansum(st[(hyrs >= 2015) & (hyrs <= Y1)][:, sel], 1).mean())
                rows.append(r)
            for ds in [d for d in D if d != "HadISDH"]:
                k = (yrs >= Y0) & np.isfinite(ann[ds]) & np.isfinite(ann["HadISDH"])
                dif = ann[ds][k] - ann["HadISDH"][k]
                r = trend_row(dif); r.update(unit=u, var=var, data=f"{ds} - HadISDH", n_boxes=int(sel.sum()), n_years=int(k.sum()))
                x, y = ann[ds][k], ann["HadISDH"][k]; t = np.arange(x.size)
                r["r_detrended"] = float(np.corrcoef(x - np.polyval(np.polyfit(t, x, 1), t), y - np.polyval(np.polyfit(t, y, 1), t))[0, 1])
                rows.append(r)
        # per-box trends (vapour pressure only, for a map)
        if var == "e":
            for b in np.flatnonzero(ok_box):
                rec = dict(box_lat=B_lat[b], box_lon=B_lon[b], land_weight=Wbox[b])
                for ds, A in D.items():
                    a = np.where(mask[:, b], A[:, b], np.nan).reshape(-1, 12)
                    y = np.where(np.isfinite(a).sum(1) >= 9, np.nanmean(a, 1), np.nan)
                    k = (yrs >= Y0) & np.isfinite(y)
                    rec[f"{ds}_tr"] = RS.theil_sen(y[k]) * 10 if k.sum() >= 30 else np.nan
                brows.append(rec)
    df = pd.DataFrame(rows); df.to_csv(OUT / "hadisdh_compare_units.csv", index=False)
    pd.DataFrame(ser).to_csv(OUT / "hadisdh_compare_series.csv", index=False)
    pd.DataFrame(brows).to_csv(OUT / "hadisdh_compare_boxes.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.4g}".format, "display.max_rows", 500)
    show = df[df.unit.isin(["SAS", "NWIP", "land", "drylands", "humid", "hyper-arid", "arid", "semi-arid", "dry sub-humid"])]
    print(show[["unit", "var", "data", "n_boxes", "tr", "tr_lo", "tr_hi", "p", "pct_per_dec", "r_detrended", "stations_1980s", "stations_2010s"]].to_string(index=False))

    # ---- Part 2: SAS drought / compound with a station-consistent humidity trend ---------------------------------
    sas = df[(df.unit == "SAS") & (df["var"] == "e")].set_index("data")
    era_tr = sas.loc["ERA5", "tr"]
    f_h = 1 - sas.loc["ERA5 - HadISDH", "tr"] / era_tr
    f_h_lo = 1 - sas.loc["ERA5 - HadISDH", "tr_hi"] / era_tr; f_h_hi = 1 - sas.loc["ERA5 - HadISDH", "tr_lo"] / era_tr
    f_cru = sas.loc["CRU", "tr"] / era_tr
    F_SET = {"f=0 (no humidity trend)": 0.0, "CRU vap": f_cru, "HadISDH low": f_h_lo, "HadISDH": f_h, "HadISDH high": f_h_hi,
             "f=1 (ERA5)": 1.0}
    print("humidity-trend fractions f:", {k: round(v, 3) for k, v in F_SET.items()}, flush=True)
    Z = np.load(OD / "monthly_pet_cf.npz"); assert (Z["sub"] == SUB).all()
    tab = regions.ar6_region_table().set_index("abbrev")
    SU = {"SAS": ar6 == tab.loc["SAS", "region_index"], "NWIP": U["NWIP"]}
    idx = np.flatnonzero(SU["SAS"] | SU["NWIP"])
    Pa = Z["actual"][:, idx].astype(np.float64); Ph = Z["lf_humidity"][:, idx].astype(np.float64)
    P = E["P"][:, SUB[idx]].astype(np.float64); heat = E["heat"][:, SUB[idx]]
    D = P - Pa; mo = np.arange(D.shape[0]) % 12; ny = D.shape[0] // 12; uy = np.arange(C.YEAR_START, C.YEAR_START + ny)
    out = []
    dr = {k: np.zeros(D.shape, bool) for k in F_SET}
    for m_ in range(12):
        i = mo == m_
        xi, al, ka, _ = S._glo_params(*S._pwm(np.sort(D[i], axis=0)))
        for k, f in F_SET.items():
            Dx = P[i] - (Ph[i] + f * (Pa[i] - Ph[i]))
            dr[k][i] = ndtri(np.clip(S._glo_cdf(Dx, xi, al, ka), 1e-6, 1 - 1e-6)) <= C.DROUGHT_THRESHOLD
    ref = pd.read_csv(OD / "drought_driver_trends.csv").set_index(["unit", "variant"])
    for u, m in SU.items():
        mm = m[idx]; ww = wc[idx] * mm
        for k, f in F_SET.items():
            for var, X in (("drought", dr[k]), ("compound", dr[k] & heat)):
                y = X.reshape(ny, 12, -1).sum(1) @ ww / ww.sum()
                pdf = RS.period_diff(y, uy, (1950, 1979), (1996, 2025)); k79 = uy >= 1979; t = trend_row(y[k79])
                out.append(dict(unit=u, case=k, f=f, var=var, change=pdf["diff"], change_lo=pdf["diff_lo"], change_hi=pdf["diff_hi"],
                                p_change=pdf["p_diff"], tr79=t["tr"], tr79_lo=t["tr_lo"], tr79_hi=t["tr_hi"], p79=t["p"]))
                if u == "SAS" and k in ("f=1 (ERA5)", "f=0 (no humidity trend)"):          # TEST vs O
                    o = ref.loc[("SAS", "actual" if f == 1 else "lf_humidity")]
                    assert abs(o[f"{var}_change"] - pdf["diff"]) < 1e-6, (u, k, var, o[f"{var}_change"], pdf["diff"])
    print("TEST passed: f=1 and f=0 reproduce O's SAS actual and lf_humidity drought/compound changes", flush=True)
    cf = pd.DataFrame(out); cf.to_csv(OUT / "sas_humidity_scaled_cf.csv", index=False)
    print(cf.to_string(index=False))


def trends_from_series():
    """2026-12-02 (R1.5): recompute the unit trend rows of hadisdh_compare_units.csv with OLS (AR(1)-adjusted t,
    robust_stats.ols_trend) from the saved annual series (hadisdh_compare_series.csv), without re-reading ERA5.
    The Theil-Sen version is kept as hadisdh_compare_units_theilsen.csv. Per-box trends (boxes file) are not reported
    in the paper and are left unchanged."""
    f = OUT / "hadisdh_compare_units.csv"
    old = pd.read_csv(f)
    if not (OUT / "hadisdh_compare_units_theilsen.csv").exists():
        old.to_csv(OUT / "hadisdh_compare_units_theilsen.csv", index=False)
    ser = pd.read_csv(OUT / "hadisdh_compare_series.csv")
    piv = ser.pivot_table(index=["unit", "var", "year"], columns="data", values="anom")
    rows = []
    for _, r in old.iterrows():
        a = piv.loc[(r.unit, r["var"])]
        yrs = a.index.values
        if " - HadISDH" in r.data:
            ds = r.data.replace(" - HadISDH", "")
            k = (yrs >= Y0) & np.isfinite(a[ds].values) & np.isfinite(a["HadISDH"].values)
            y = a[ds].values[k] - a["HadISDH"].values[k]
        else:
            k = (yrs >= Y0) & (yrs <= Y1) & np.isfinite(a[r.data].values)
            y = a[r.data].values[k]
        o = RS.ols_trend(y)
        rr = r.to_dict(); rr.update(tr=o["slope"] * 10, tr_lo=o["lo"] * 10, tr_hi=o["hi"] * 10, p=o["p"])
        if np.isfinite(rr.get("clim_mean", np.nan)):
            rr["pct_per_dec"] = 100 * rr["tr"] / rr["clim_mean"]
        rows.append(rr)
    pd.DataFrame(rows).to_csv(f, index=False)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.float_format", "{:.4g}".format)
    print(d[(d["var"] == "e") & d.unit.isin(["land", "drylands", "humid", "hyper-arid", "arid", "semi-arid", "SAS", "SAH", "MED"])][
        ["unit", "data", "tr", "tr_lo", "tr_hi", "p"]].to_string(index=False))


if __name__ == "__main__":
    trends_from_series() if sys.argv[1:] == ["--trends-only"] else main()
