"""L: is the land-compound vs AMO (and NAO) interannual correlation an artefact of the edge-truncated
21-yr running mean used for detrending (chd.enso._running_mean_years)? Compares all years, interior years
with a full window, record ends only, and first differences. Output: analysis_data/audit/amo_edge_check.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import enso

YEARS = np.arange(1950, 2026)
y = pd.read_csv(ROOT / "analysis_data/swap/era5_1950_2025_series.csv", index_col=0)["land|compound|actual"].values


def wide(path, skip, missing):
    rows = []
    for line in open(path).read().splitlines()[skip:]:
        p = line.split()
        if len(p) == 13 and p[0].isdigit():
            rows.append([int(p[0])] + [float(x) for x in p[1:]])
    df = pd.DataFrame(rows).set_index(0); s = df.stack()
    s.index = pd.to_datetime([f"{a}-{m:02d}-01" for a, m in s.index]); return s.where(np.abs(s) < missing).astype(float)


def long(path):
    d = pd.read_csv(path, sep=r"\s+", header=None, names=["y", "m", "v"])
    return pd.Series(d.v.values, index=pd.to_datetime(dict(year=d.y, month=d.m, day=1)))


def ann(s):   # requires 12 FINITE months (fixes the partial-year issue, AUDIT_REPORT B6)
    return np.array([s[s.index.year == yy].mean() if np.isfinite(s[s.index.year == yy]).sum() == 12 else np.nan for yy in YEARS])


def djf(s):
    return np.array([np.mean([s.get(pd.Timestamp(yy - 1, 12, 1), np.nan), s.get(pd.Timestamp(yy, 1, 1), np.nan),
                              s.get(pd.Timestamp(yy, 2, 1), np.nan)]) for yy in YEARS])


IND = ROOT / "analysis_data/indices"
idx = {"AMO (annual)": ann(wide(IND / "amo_psl.txt", 1, 90)), "NAO (annual mean)": ann(long(IND / "nao_cpc.txt")),
       "NAO (DJF)": djf(long(IND / "nao_cpc.txt"))}
rm = lambda a: np.asarray(a, float) - enso._running_mean_years(np.asarray(a, float))
ya = rm(y); rows = []
for name, x in idx.items():
    xa = rm(x); last = YEARS[np.isfinite(x)].max()
    for lab, k in (("all years", np.isfinite(xa)), ("interior (full 21-yr window)", np.isfinite(xa) & (YEARS >= 1960) & (YEARS <= last - 10)),
                   ("record ends only", np.isfinite(xa) & ((YEARS < 1960) | (YEARS > last - 10)))):
        r, p = stats.pearsonr(xa[k], ya[k]); rows.append(dict(index=name, sample=lab, n=int(k.sum()), r=r, p=p))
    d = np.isfinite(np.diff(x))
    r, p = stats.pearsonr(np.diff(x)[d], np.diff(y)[d]); rows.append(dict(index=name, sample="first differences", n=int(d.sum()), r=r, p=p))
df = pd.DataFrame(rows); df.to_csv(ROOT / "analysis_data/audit/amo_edge_check.csv", index=False)
pd.set_option("display.float_format", "{:.3g}".format); print(df.to_string(index=False))
