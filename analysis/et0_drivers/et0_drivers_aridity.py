"""O: what does "evaporative demand" mean physically, by aridity class? (audit items 4-5; R3.3, R2 G1)

Generalises south_asia/sas_et0_drivers.py from South Asia to all land, on a regular 2x2 subsample of
the ERA5 analysis-land cells (every 2nd row and column: ~62k cells, an unbiased 0.5-deg-spaced sample).

Pass 1 `extract` (slow, ~1 h, reads L1 off the USB JBOD once, single reader): daily tasmax, tasmin, rs,
    rl, u2, ea, ps for the sample cells -> analysis_data/et0_drivers/l1_<var>.npy (T, n) float32.
Pass 2 `compute`:
  TEST  daily ET0 from chd.pet.et0_fao56 summed to months must equal the pipeline L2 PET at these cells.
  Driver counterfactuals, one driver group at a time (temperature = tasmax+tasmin, humidity = ea,
  shortwave = rs, longwave = rl, wind = u2, pressure = ps), two kinds:
    "lf"   the driver's low-frequency change is removed: X - (cubic(year) - mean), cubic fitted per cell
           to the driver's annual means 1950-2025 (keeps the seasonal cycle and all interannual/daily
           variability; variance-preserving, so the SPEI transform stays comparable);
    "clim" the driver is replaced by its 1950-2025 day-of-year climatology (as in sas_et0_drivers.py).
  Plus "all drivers lf-detrended".
  Outputs per aridity class / drylands / land / selected AR6 regions:
    ET0 annual-total trend (Theil-Sen, full and 1979-2025) and each driver's contribution
      = trend(actual) - trend(counterfactual);
    drought-month and compound-month trends when PET comes from each "lf" counterfactual, with SPEI-1
      computed through the GLO distribution fitted to the ACTUAL D = P - PET (as in the submitted
      P/PET counterfactual), P = ERA5, heat = the submitted ERA5 heatwave months.
  The "temperature" counterfactual answers "how much of the compound trend is temperature entering the
  index twice (via heatwaves and via PET)".
Outputs: analysis_data/et0_drivers/{et0_driver_trends.csv, drought_driver_trends.csv, monthly_pet_cf.npz}
usage: python et0_drivers_aridity.py extract | compute
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis/statistics"))
import config as C

OUT = ROOT / "analysis_data" / "et0_drivers"; OUT.mkdir(exist_ok=True)
VARS = ["tasmax", "tasmin", "rs", "rl", "u2", "ea", "ps"]
YEARS = list(range(C.YEAR_START, C.YEAR_END + 1))
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
_cell = E["cell"]
_r, _c = _cell // 1440, _cell % 1440
SUB = np.flatnonzero((_r % 2 == 0) & (_c % 2 == 0))          # indices into the land-cell axis
CELLS = _cell[SUB]; RR, CC = CELLS // 1440, CELLS % 1440


def extract():
    import xarray as xr
    t0 = time.time()
    T = sum(pd.Timestamp(y, m, 1).days_in_month for y in YEARS for m in range(1, 13))
    mm = {v: np.lib.format.open_memmap(OUT / f"l1_{v}.npy", mode="w+", dtype=np.float32, shape=(T, SUB.size)) for v in VARS}
    times = np.empty(T, "datetime64[ns]")
    off = 0
    for y in YEARS:
        for m in range(1, 13):
            z = xr.open_zarr(C.daily_month_zarr(y, m))
            n = z.sizes["time"]
            for v in VARS:
                mm[v][off:off + n] = z[v].values[:, RR, CC]
            times[off:off + n] = z["time"].values
            off += n
        for v in VARS:
            mm[v].flush()
        print(y, f"{time.time() - t0:.0f}s", flush=True)
    np.save(OUT / "l1_times.npy", times.astype("datetime64[ns]").astype("int64"))
    np.save(OUT / "l1_sub_index.npy", SUB)
    print("extracted", SUB.size, "cells", flush=True)


def compute():
    from chd import pet, spei as S, drylands, regions
    from scipy.special import ndtri
    import robust_stats as RS
    t0 = time.time()
    assert (np.load(OUT / "l1_sub_index.npy") == SUB).all()
    times = pd.DatetimeIndex(np.load(OUT / "l1_times.npy").astype("datetime64[ns]"))
    F = {v: np.load(OUT / f"l1_{v}.npy", mmap_mode="r") for v in VARS}
    yr = times.year.values; doy = times.dayofyear.values
    uy = np.array(YEARS); ny = uy.size
    ym = yr * 12 + times.month.values - 1
    um, inv = np.unique(ym, return_inverse=True)
    N = SUB.size
    # ---- driver annual means, cubic low-frequency fit, doy climatology -------------------------------------
    tt = (uy - uy.mean()) / uy.std()
    V = np.column_stack([np.ones(ny), tt, tt ** 2, tt ** 3])
    lf, clim = {}, {}
    for v in VARS:
        A = np.stack([np.asarray(F[v][yr == y]).mean(0) for y in uy])            # (ny, N)
        coef, *_ = np.linalg.lstsq(V, A, rcond=None)
        fit = V @ coef
        lf[v] = (fit - fit.mean(0)).astype(np.float32)                              # (ny, N) anomaly of the LF part
        s = np.zeros((366, N)); cnt = np.zeros(366)
        for y in uy:
            k = yr == y                                   # each doy occurs once per year -> plain fancy indexing
            s[doy[k] - 1] += np.asarray(F[v][k], np.float64); cnt[doy[k] - 1] += 1
        clim[v] = (s / cnt[:, None]).astype(np.float32)
        print("prep", v, f"{time.time() - t0:.0f}s", flush=True)
    groups = {"temperature": ("tasmax", "tasmin"), "humidity": ("ea",), "shortwave": ("rs",),
              "longwave": ("rl",), "wind": ("u2",), "pressure": ("ps",)}
    variants = ["actual"] + [f"lf_{g}" for g in groups] + ["lf_all"] + [f"clim_{g}" for g in groups]
    PETm = {k: np.zeros((um.size, N), np.float32) for k in variants}
    for y in uy:
        k = np.flatnonzero(yr == y); yi = y - uy[0]
        X = {v: np.asarray(F[v][k]) for v in VARS}
        Xlf = {v: X[v] - lf[v][yi][None] for v in VARS}
        Xcl = {v: clim[v][doy[k] - 1] for v in VARS}
        mi = inv[k]
        starts = np.r_[0, np.flatnonzero(np.diff(mi)) + 1]; mrows = mi[starts]   # months are contiguous in time
        for var in variants:
            if var == "actual":
                kw = X
            elif var == "lf_all":
                kw = Xlf
            elif var.startswith("lf_"):
                g = groups[var[3:]]; kw = {v: (Xlf[v] if v in g else X[v]) for v in VARS}
            else:
                g = groups[var[5:]]; kw = {v: (Xcl[v] if v in g else X[v]) for v in VARS}
            e = pet.et0_fao56(kw["tasmax"], kw["tasmin"], kw["rs"], kw["rl"], kw["u2"], kw["ea"], kw["ps"])
            PETm[var][mrows] += np.add.reduceat(e, starts, axis=0).astype(np.float32)
        if y % 10 == 0:
            print("ET0", y, f"{time.time() - t0:.0f}s", flush=True)
    l2 = E["PET"][:, SUB]
    err = float(np.abs(PETm["actual"] - l2).max())
    print(f"TEST monthly ET0 vs pipeline L2 PET: max |diff| = {err:.5f} mm/month (mean {l2.mean():.1f})", flush=True)
    assert err < 0.05, "ET0 reconstruction does not match L2"
    np.savez_compressed(OUT / "monthly_pet_cf.npz", sub=SUB, **PETm)
    # ---- units ------------------------------------------------------------------------------------------------
    lat = E["lat"][RR]; w = np.cos(np.deg2rad(lat)); ai = E["ai"][SUB]; ar6 = E["ar6"][SUB]
    units = {lab: (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
             for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
    units["drylands"] = ai < 0.65; units["land"] = np.ones(N, bool)
    tab = regions.ar6_region_table().set_index("abbrev")
    for ab in ["SAH", "ARP", "WCA", "MED", "SAS", "EAS", "WNA", "CNA", "SAU", "CAF", "NEAF", "SEAF", "WSAF", "NES", "SAM"]:
        units[ab] = ar6 == tab.loc[ab, "region_index"]
    k79 = uy >= 1979
    rows = []
    for u, m in units.items():
        ww = w * m
        ann = {var: PETm[var].reshape(ny, 12, N).sum(1) @ ww / ww.sum() for var in variants}
        a = ann["actual"]
        rec = dict(unit=u, n_cells=int(m.sum()), et0_mean=a.mean(), et0_tr_full=RS.theil_sen(a) * 10, et0_tr79=RS.theil_sen(a[k79]) * 10,
                   et0_tr79_p=RS.trend_tests(a[k79])["p_conservative"])
        for var in variants[1:]:
            rec[f"contrib79_{var}"] = rec["et0_tr79"] - RS.theil_sen(ann[var][k79]) * 10
            rec[f"contrib_full_{var}"] = rec["et0_tr_full"] - RS.theil_sen(ann[var]) * 10
        rows.append(rec)
    pd.DataFrame(rows).to_csv(OUT / "et0_driver_trends.csv", index=False)
    # ---- drought / compound with each PET counterfactual (actual-D GLO fit) ---------------------------------
    P = E["P"][:, SUB].astype(np.float64)
    heat = E["heat"][:, SUB]
    D = P - PETm["actual"]
    mo = np.arange(D.shape[0]) % 12
    dr = {var: np.zeros(D.shape, bool) for var in ["actual"] + [v for v in variants if v.startswith("lf_")]}
    for mm_ in range(12):
        i = mo == mm_
        xi, al, ka, l2_ = S._glo_params(*S._pwm(np.sort(D[i], axis=0)))
        for var in dr:
            Dx = P[i] - PETm[var][i]
            dr[var][i] = ndtri(np.clip(S._glo_cdf(Dx, xi, al, ka), 1e-6, 1 - 1e-6)) <= C.DROUGHT_THRESHOLD
    drows = []
    for u, m in units.items():
        ww = w * m
        for var in dr:
            dy = dr[var].reshape(ny, 12, N).sum(1) @ ww / ww.sum()
            cy = (dr[var] & heat).reshape(ny, 12, N).sum(1) @ ww / ww.sum()
            drows.append(dict(unit=u, variant=var, drought_tr_full=RS.theil_sen(dy) * 10, drought_tr79=RS.theil_sen(dy[k79]) * 10,
                              drought_change=dy[46:].mean() - dy[:30].mean(), compound_tr_full=RS.theil_sen(cy) * 10,
                              compound_tr79=RS.theil_sen(cy[k79]) * 10, compound_change=cy[46:].mean() - cy[:30].mean()))
    dd = pd.DataFrame(drows)
    base = dd[dd.variant == "actual"].set_index("unit")
    for col in ["drought_tr_full", "drought_tr79", "drought_change", "compound_tr_full", "compound_tr79", "compound_change"]:
        dd[f"{col}_contrib"] = dd.apply(lambda r: base.loc[r.unit, col] - r[col], axis=1)
    dd.to_csv(OUT / "drought_driver_trends.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_columns", 40)
    print(pd.DataFrame(rows).set_index("unit")[["et0_mean", "et0_tr_full", "et0_tr79"] + [f"contrib79_lf_{g}" for g in groups] + ["contrib79_lf_all"]].to_string())
    print(dd[dd.unit.isin(["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands", "land"])].pivot(
        index="unit", columns="variant", values="drought_tr_full_contrib").to_string())
    print(dd[dd.unit.isin(["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands", "land"])].pivot(
        index="unit", columns="variant", values="compound_tr_full_contrib").to_string())
    print("done", f"{time.time() - t0:.0f}s")


def trends():
    """2026-12-02 (R1.5): rebuild et0_driver_trends.csv with OLS slopes (AR(1)-adjusted t for the ET0 trend) from the
    saved monthly ET0 counterfactuals (monthly_pet_cf.npz), without recomputing ET0. With OLS the single-group
    contributions trend(actual) - trend(counterfactual) are exact differences of linear slopes. The previous
    (Theil-Sen) table is kept as et0_driver_trends_theilsen.csv."""
    from chd import drylands, regions
    import robust_stats as RS
    old = OUT / "et0_driver_trends.csv"
    if old.exists() and not (OUT / "et0_driver_trends_theilsen.csv").exists():
        old.rename(OUT / "et0_driver_trends_theilsen.csv")
    Z = np.load(OUT / "monthly_pet_cf.npz")
    assert (Z["sub"] == SUB).all()
    variants = [k for k in Z.files if k != "sub"]
    uy = np.array(YEARS); ny = uy.size; N = SUB.size
    lat = E["lat"][RR]; w = np.cos(np.deg2rad(lat)); ai = E["ai"][SUB]; ar6 = E["ar6"][SUB]
    units = {lab: (ai >= drylands.AI_CLASS_EDGES[i]) & (ai < drylands.AI_CLASS_EDGES[i + 1])
             for i, lab in enumerate(drylands.AI_CLASS_LABELS)}
    units["drylands"] = ai < 0.65; units["land"] = np.ones(N, bool)
    tab = regions.ar6_region_table().set_index("abbrev")
    for ab in ["SAH", "ARP", "WCA", "MED", "SAS", "EAS", "WNA", "CNA", "SAU", "CAF", "NEAF", "SEAF", "WSAF", "NES", "SAM"]:
        units[ab] = ar6 == tab.loc[ab, "region_index"]
    ANN = {var: Z[var].reshape(ny, 12, N).sum(1).astype(np.float64) for var in variants}
    k79 = uy >= 1979
    ols = lambda y: float(np.polyfit(np.arange(y.size, dtype=float), y, 1)[0])
    rows = []
    for u, m in units.items():
        ww = w * m
        ann = {var: ANN[var] @ ww / ww.sum() for var in variants}
        a = ann["actual"]; o = RS.ols_trend(a[k79])
        rec = dict(unit=u, n_cells=int(m.sum()), et0_mean=a.mean(), et0_tr_full=ols(a) * 10, et0_tr79=o["slope"] * 10,
                   et0_tr79_lo=o["lo"] * 10, et0_tr79_hi=o["hi"] * 10, et0_tr79_p=o["p"])
        for var in variants:
            if var == "actual":
                continue
            rec[f"contrib79_{var}"] = rec["et0_tr79"] - ols(ann[var][k79]) * 10
            rec[f"contrib_full_{var}"] = rec["et0_tr_full"] - ols(ann[var]) * 10
        rows.append(rec)
    df = pd.DataFrame(rows); df.to_csv(OUT / "et0_driver_trends.csv", index=False)
    pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format)
    print(df.set_index("unit")[["et0_mean", "et0_tr79", "et0_tr79_p"] + [c for c in df.columns if c.startswith("contrib79_lf_")]].to_string())


if __name__ == "__main__":
    {"extract": extract, "compute": compute, "trends": trends}[sys.argv[1]]()
