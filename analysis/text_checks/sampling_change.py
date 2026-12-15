"""Supplementary Note 2 / Fig. 1 / Table 4 on the revision's metrics (2026-12-02, R1.5-R1.6 consistency).

The 6-hourly-versus-hourly test (120 land cells, 24 per aridity class; the full chain re-run with all 24 hourly
values, co-author check of 2026-10-08) was summarised in the submission by full-record Theil-Sen trends with the
pymannkendall Hamed-Rao p. The revision describes change by the 1996-2025 minus 1950-1979 difference of means
(primary) and OLS trends over 1979-2025 (secondary), so this script re-expresses the same annual series that way:
  per class and for all 120 cells (cosine-weighted mean series): change with 4 and 24 hours, p of each change
  (robust_stats.period_diff, t with effective n), OLS trend 1979-2025 with 4 and 24 hours;
  all cells: 4 h minus 24 h difference of the change, 95% bootstrap interval over cells (2,000 resamples, seed 1);
  per cell: changes with 4 and 24 hours (for Supplementary Fig. 1) and their correlation.
Inputs: analysis/sampling_validation/{validation_annual.npz,
validation_points.csv, points.csv}. Outputs: analysis_data/text_checks/sampling_change_{classes,cells}.csv.
Run from the repo root: python3 analysis/text_checks/sampling_change.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/statistics"))
import robust_stats as RS

SD = ROOT / "analysis/sampling_validation"
OUT = ROOT / "analysis_data/text_checks"; OUT.mkdir(exist_ok=True)
A = np.load(SD / "validation_annual.npz")
pts = pd.read_csv(SD / "points.csv").set_index("pid").loc[A["pid"]]
vp = pd.read_csv(SD / "validation_points.csv").set_index("pid").loc[A["pid"]]
yrs = np.arange(1950, 2026); w = np.cos(np.deg2rad(pts["lat"].values))
EARLY, LATE = (1950, 1979), (1996, 2025)
ke = (yrs >= EARLY[0]) & (yrs <= EARLY[1]); kl = (yrs >= LATE[0]) & (yrs <= LATE[1]); k79 = yrs >= 1979
CLS = ["hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "all"]

rows = []
for c in CLS:
    m = np.ones(len(pts), bool) if c == "all" else (pts["cls"].values == c)
    rec = dict(cls=c, n=int(m.sum()))
    for v in ("compound", "heat", "drought"):
        for tag, lab in (("6h", "4h"), ("24h", "24h")):
            s = (A[f"{v}_{tag}"][m] * w[m, None]).sum(0) / w[m].sum()
            pdif = RS.period_diff(s, yrs, EARLY, LATE); o = RS.ols_trend(s[k79])
            rec.update({f"{v}_change_{lab}": pdif["diff"], f"{v}_p_{lab}": pdif["p_diff"], f"{v}_pct_{lab}": pdif["pct"],
                        f"{v}_tr79_{lab}": o["slope"] * 10, f"{v}_p79_{lab}": o["p"]})
        rec[f"{v}_agree"] = float(vp[f"{v}_month_agree"].values[m].mean())       # unweighted, as in the submitted table
        if c == "all":
            rng = np.random.default_rng(1); idx = np.flatnonzero(m); d = []
            for _ in range(2000):
                k = rng.choice(idx, idx.size)
                s6 = (A[f"{v}_6h"][k] * w[k, None]).sum(0) / w[k].sum(); s24 = (A[f"{v}_24h"][k] * w[k, None]).sum(0) / w[k].sum()
                d.append((s6[kl].mean() - s6[ke].mean()) - (s24[kl].mean() - s24[ke].mean()))
            rec[f"{v}_diff_lo"], rec[f"{v}_diff_hi"] = np.percentile(d, [2.5, 97.5])
    rec["dTmax"] = float(vp["tmax_deficit_mean"].values[m].mean())                 # unweighted, as in the submitted table
    rows.append(rec)
cl = pd.DataFrame(rows); cl.to_csv(OUT / "sampling_change_classes.csv", index=False)

cells = pd.DataFrame(dict(pid=A["pid"], cls=pts["cls"].values, lat=pts["lat"].values))
for v in ("compound", "heat", "drought"):
    for tag, lab in (("6h", "4h"), ("24h", "24h")):
        X = A[f"{v}_{tag}"]
        cells[f"{v}_change_{lab}"] = X[:, kl].mean(1) - X[:, ke].mean(1)
cells.to_csv(OUT / "sampling_change_cells.csv", index=False)

pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format)
print(cl.T.to_string())
for v in ("compound", "heat", "drought"):
    print(v, "per-cell change r(4h, 24h) = %.3f" % np.corrcoef(cells[f"{v}_change_4h"], cells[f"{v}_change_24h"])[0, 1])
a = cl.set_index("cls").loc["all"]
for v in ("compound", "heat", "drought"):
    print(f"{v}: change 4h {a[f'{v}_change_4h']:.3f} vs 24h {a[f'{v}_change_24h']:.3f} "
          f"(4h/24h = {a[f'{v}_change_4h'] / a[f'{v}_change_24h']:.3f}; diff 95% {a[f'{v}_diff_lo']:.3f} to {a[f'{v}_diff_hi']:.3f})")
r = cl.set_index("cls")
print("hyper-arid/humid compound change ratio: 4h %.2f, 24h %.2f" % (r.loc["hyper-arid", "compound_change_4h"] / r.loc["humid", "compound_change_4h"],
                                                                     r.loc["hyper-arid", "compound_change_24h"] / r.loc["humid", "compound_change_24h"]))
