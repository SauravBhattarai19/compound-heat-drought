"""Step 3: precipitation-swap experiments (answers R1 ERA5-precipitation / Wang et al. 2026, R2 data choice).

Every experiment uses the SUBMITTED definition and code path -- SPEI-1 = GLO/L-moment fit of
D = P - PET per cell and calendar month over the experiment's window (spei.py functions),
drought = SPEI-1 <= -1, compound = ERA5 heatwave month (1961-1990 T90) AND drought -- and changes
ONLY the input named in the experiment. The same fitted distribution transforms the
precipitation-only (P - PET_clim) and PET-only (P_clim - PET) counterfactual balances, as in
manuscript_figures.export_aridity_driver_decomposition.

Outputs (analysis_data/swap/): <exp>_series.csv (annual area-weighted series per group/var/key),
<exp>_cells.npz (per-cell annual compound and drought counts, actual only).
usage: python run_swap.py [exp ...]   (default: all experiments whose inputs exist)
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtri

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import spei as S
from chd import drylands
from chd import regions

CACHE = ROOT / "analysis_data" / "cache"
OUT = ROOT / "analysis_data" / "swap"
OUT.mkdir(exist_ok=True)
THR = -1.0
t0 = time.time()

E = np.load(CACHE / "era5_land.npz")
etime = pd.DatetimeIndex(E["time"])
cell, lat2 = E["cell"], np.repeat(E["lat"], E["lon"].size)[E["cell"]]
ai, ar6 = E["ai"], E["ar6"]
W = np.cos(np.deg2rad(lat2)).astype(np.float64)


def load(name):
    if name == "era5_P":
        return E["P"], etime
    if name == "era5_PET":
        return E["PET"], etime
    d = np.load(CACHE / f"{name}_land.npz")
    return d["X"], pd.DatetimeIndex(d["time"])


# experiment: (P source, PET source, first year, last year)
EXPS = {
    "era5_1950_2025": ("era5_P", "era5_PET", 1950, 2025),   # = submitted (sanity check)
    "era5_1950_2020": ("era5_P", "era5_PET", 1950, 2020),   # reference for GPCC
    "era5_1981_2025": ("era5_P", "era5_PET", 1981, 2025),   # reference for CHIRPS
    "cruP_era5PET_1950_2025": ("cru_pre", "era5_PET", 1950, 2025),
    "cruP_cruPET_1950_2025": ("cru_pre", "cru_pet", 1950, 2025),
    "gpccP_era5PET_1950_2020": ("gpcc", "era5_PET", 1950, 2020),
    "chirpsP_era5PET_1981_2025": ("chirps", "era5_PET", 1981, 2025),
    "cruP_era5PET_1981_2025": ("cru_pre", "era5_PET", 1981, 2025),
    # ERA5 reference restricted to the CHIRPS footprint (60S-60N), for like-for-like comparison
    "era5_1981_2025_chirpsmask": ("era5_P", "era5_PET", 1981, 2025, "chirps"),
    # PET choice (analysis I, R2): ERA5's own potential evaporation instead of FAO-56 PM ET0
    "era5P_pevPET_1950_2025": ("era5_P", "era5_pev", 1950, 2025),
    # Africa recheck (2026-11-03): TAMSAT v3.1 (Africa, 1983-2025) and every other source on TAMSAT cells/years
    "tamsatP_era5PET_1983_2025": ("tamsat", "era5_PET", 1983, 2025),
    "era5_1983_2025_tamsatmask": ("era5_P", "era5_PET", 1983, 2025, "tamsat"),
    "chirpsP_era5PET_1983_2025_tamsatmask": ("chirps", "era5_PET", 1983, 2025, "tamsat"),
    "cruP_era5PET_1983_2025_tamsatmask": ("cru_pre", "era5_PET", 1983, 2025, "tamsat"),
    "gpccP_era5PET_1983_2020_tamsatmask": ("gpcc", "era5_PET", 1983, 2020, "tamsat"),
    "era5_1983_2020_tamsatmask": ("era5_P", "era5_PET", 1983, 2020, "tamsat"),
}


def window(X, tt, y0, y1):
    k = (tt.year >= y0) & (tt.year <= y1)
    return X[k], tt[k]


def groups():
    g = {"land": np.ones(cell.size, bool), "drylands": ai < 0.65}
    edges, labs = drylands.AI_CLASS_EDGES, drylands.AI_CLASS_LABELS
    for i, lab in enumerate(labs):
        g[lab] = (ai >= edges[i]) & (ai < edges[i + 1])
    tab = regions.ar6_region_table()
    for _, r in tab.iterrows():
        m = ar6 == r["region_index"]
        if m.any():
            g[r["abbrev"]] = m
    return g


def run(exp):
    ps, es, y0, y1 = EXPS[exp][:4]
    P, tp = window(*load(ps), y0, y1)
    PET, te = window(*load(es), y0, y1)
    heat, th = window(E["heat"], etime, y0, y1)
    assert (tp == te).all() and (tp == th).all(), "time axes differ"
    T, N = P.shape
    ny = T // 12
    ok = np.isfinite(P).all(0) & np.isfinite(PET).all(0)
    if len(EXPS[exp]) > 4:  # restrict to another data set's footprint
        ok &= np.isfinite(window(*load(EXPS[exp][4]), y0, y1)[0]).all(0)
    D = (P - PET).astype(np.float64)
    m = np.arange(T) % 12
    drt = {k: np.zeros((T, N), bool) for k in ("actual", "P_only", "PET_only")}
    valid_fit = np.ones(N, bool)
    for mm in range(12):
        idx = m == mm
        Dm = np.where(ok, D[idx], 0.0)
        xi, a, kap, l2 = S._glo_params(*S._pwm(np.sort(Dm, axis=0)))
        v = np.isfinite(xi) & np.isfinite(a) & np.isfinite(kap) & (a > 0) & (l2 > 0) & (np.abs(kap) < 1)
        valid_fit &= v
        Pc, PETc = P[idx].mean(0), PET[idx].mean(0)
        for key, Dx in (("actual", D[idx]), ("P_only", P[idx] - PETc), ("PET_only", Pc - PET[idx])):
            z = ndtri(np.clip(S._glo_cdf(Dx, xi, a, kap), 1e-6, 1 - 1e-6))
            drt[key][idx] = (z <= THR) & v
    use = ok & valid_fit
    rows = {}
    yrs = np.arange(y0, y0 + ny)
    G = groups()
    ann = {}
    for key in drt:
        ann[("drought", key)] = drt[key].reshape(ny, 12, N).sum(1).astype(np.float32)
        ann[("compound", key)] = (drt[key] & heat).reshape(ny, 12, N).sum(1).astype(np.float32)
    ann[("heat", "actual")] = heat.reshape(ny, 12, N).sum(1).astype(np.float32)
    for gname, gm in G.items():
        mk = gm & use
        w = W * mk
        if w.sum() == 0:
            continue
        for (var, key), A in ann.items():
            rows[f"{gname}|{var}|{key}"] = A @ w / w.sum()
        rows[f"{gname}|_area_share"] = np.full(ny, w.sum() / (W * gm).sum())
    df = pd.DataFrame(rows, index=yrs)
    df.to_csv(OUT / f"{exp}_series.csv")
    np.savez_compressed(OUT / f"{exp}_cells.npz", use=use,
                        compound=ann[("compound", "actual")].astype(np.int8),
                        drought=ann[("drought", "actual")].astype(np.int8), years=yrs)
    print(f"{exp}: N_used={use.sum()}/{N}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    todo = sys.argv[1:] or list(EXPS)
    for exp in todo:
        need = [s for s in EXPS[exp][:2] + EXPS[exp][4:] if not s.startswith("era5")]
        if all((CACHE / f"{s}_land.npz").exists() for s in need):
            run(exp)
        else:
            print(f"skip {exp}: missing {need}", flush=True)
