"""24-HOUR VERSION (2027-01-01): monthly FAO-56 step with soil heat flux; "clim" = calendar-month climatology.
O: what does "evaporative demand" mean physically, by aridity class? (audit items 4-5; R3.3, R2 G1)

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


ND = np.array([pd.Timestamp(y, m, 1).days_in_month for y in YEARS for m in range(1, 13)])
H24 = ROOT / "analysis_data/h24"                       # 24-hour fields on the land cells (sampling)


def extract():
    """Daily fields needed by south_asia/hadisdh_humidity.py on the subsample, from the NVMe land copies."""
    from concurrent.futures import ThreadPoolExecutor
    off = np.r_[0, ND.cumsum()]; ym = [(y, m) for y in YEARS for m in range(1, 13)]
    for v in ("ea", "ps", "tasmax", "tasmin"):
        mm = np.lib.format.open_memmap(OUT / f"l1_{v}.npy", mode="w+", dtype=np.float32, shape=(int(off[-1]), SUB.size))
        def put(i): mm[off[i]:off[i + 1]] = np.load(H24 / f"land_daily/{v}/{ym[i][0]}_{ym[i][1]:02d}.npy")[:, SUB]
        with ThreadPoolExecutor(8) as ex: list(ex.map(put, range(912)))
        mm.flush(); print("extracted", v, flush=True)
    np.save(OUT / "l1_times.npy", (np.datetime64("1950-01-01") + np.arange(off[-1])).astype("datetime64[ns]").astype("int64"))
    np.save(OUT / "l1_sub_index.npy", SUB)


def compute():
    """Monthly FAO-56 step (pet.monthly_et0, soil heat flux included), 24-hour inputs."""
    from chd import pet, spei as S, drylands, regions
    from scipy.special import ndtri
    import robust_stats as RS
    t0 = time.time(); uy = np.array(YEARS); ny = uy.size; N = SUB.size
    Z = np.load(H24 / "PET.npz"); X = {v: Z["mean_" + v][:, SUB].astype(np.float64) for v in VARS}
    # ---- driver annual means, cubic low-frequency fit, calendar-month climatology --------------------------------
    tt = (uy - uy.mean()) / uy.std()
    V = np.column_stack([np.ones(ny), tt, tt ** 2, tt ** 3]); nd = ND.reshape(ny, 12, 1)
    lf, clim = {}, {}
    for v in VARS:
        Y = X[v].reshape(ny, 12, N); An = (Y * nd).sum(1) / nd.sum(1)                # (ny, N) annual means
        fit = V @ np.linalg.lstsq(V, An, rcond=None)[0]
        lf[v] = np.repeat(fit - fit.mean(0), 12, axis=0)                             # (912, N) anomaly of the LF part
        clim[v] = np.tile(Y.mean(0), (ny, 1))
    groups = {"temperature": ("tasmax", "tasmin"), "humidity": ("ea",), "shortwave": ("rs",),
              "longwave": ("rl",), "wind": ("u2",), "pressure": ("ps",)}
    variants = ["actual"] + [f"lf_{g}" for g in groups] + ["lf_all"] + [f"clim_{g}" for g in groups]
    PETm = {}
    for var in variants:
        g = () if var == "actual" else tuple(VARS) if var == "lf_all" else groups[var.split("_", 1)[1]]
        kw = {v: (X[v] if v not in g else clim[v] if var.startswith("clim_") else X[v] - lf[v]) for v in VARS}
        PETm[var] = pet.monthly_et0(kw, ND)
        print("ET0", var, f"{time.time() - t0:.0f}s", flush=True)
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
