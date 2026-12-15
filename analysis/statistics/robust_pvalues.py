"""L: re-export every aggregate-series trend p-value quoted in the FINDINGS with the size-correct test
(robust_stats.p_trend), next to pymannkendall's Hamed-Rao p used so far, and flag changed conclusions.

Series: every analysis_data/swap/*_series.csv (all groups: land, aridity classes, drylands, AR6 regions;
compound / drought / heat; actual and P-only / PET-only keys), the 1-deg land series (H), and the
per-person exposure series (D). Windows: full window and 1979-end.
Output: analysis_data/audit/robust_pvalues.csv and robust_pvalues_changed.csv
"""
import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

HERE = Path(__file__).parent; ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import robust_stats as RS
DR = ROOT / "analysis_data"


def series_list():
    out = []
    for f in sorted((DR / "swap").glob("*_series.csv")):
        d = pd.read_csv(f, index_col=0)
        for c in d.columns:
            if c.endswith("_area_share"):
                continue
            out.append((f"swap/{f.stem[:-7]}", c, d[c]))
    ls = pd.read_csv(DR / "obs1deg/land_series.csv", index_col=0)
    for c in ls.columns:
        out.append(("obs1deg/land_series", c, ls[c].dropna()))
    for f in sorted((DR / "exposure").glob("series_*.csv")):
        d = pd.read_csv(f, index_col=0)
        for c in d.columns:
            if c.startswith(("perperson", "cropfreq")):
                out.append((f"exposure/{f.stem}", c, d[c]))
    return out


def one(item):
    src, col, s = item
    s = s.dropna(); rows = []
    for win, k in (("full", np.ones(len(s), bool)), ("1979-end", s.index.values >= 1979)):
        y = s.values[k].astype(float)
        if y.size < 20 or np.nanstd(y) == 0:
            continue
        r = RS.trend_tests(y, bb=False)
        rows.append(dict(source=src, series=col, window=win, first=int(s.index[k][0]), last=int(s.index[k][-1]),
                         ts_per_dec=r["ts"] * 10, ols_per_dec=r["ols"] * 10, rho1=r["rho1"], p_hr_pmk=r["p_hr_pmk_all_lags"],
                         hr_factor_pmk=r["hr_factor_pmk_all_lags"], p_trend=r["p_trend"], hr_factor_ar1=r["hr_factor_ar1"]))
    return rows


if __name__ == "__main__":
    items = series_list()
    with Pool(64) as p:
        rows = [r for rr in p.map(one, items, chunksize=20) for r in rr]
    df = pd.DataFrame(rows)
    df["sig_pmk"] = df.p_hr_pmk < 0.05
    df["sig_trend"] = df.p_trend < 0.05
    df.to_csv(DR / "audit/robust_pvalues.csv", index=False)
    ch = df[(df.sig_pmk != df.sig_trend) | df.p_hr_pmk.isna()]
    ch.to_csv(DR / "audit/robust_pvalues_changed.csv", index=False)
    print(f"{len(df)} series-windows; pmk factor < 1 in {int((df.hr_factor_pmk < 1).sum())}, NaN p in {int(df.p_hr_pmk.isna().sum())}; "
          f"significance changes in {int((df.sig_pmk != df.sig_trend).sum())}")
    key = ch[ch.series.str.contains(r"^(land|drylands|humid|hyper-arid|arid|semi-arid|dry sub-humid)\|", regex=True)
             & ch.series.str.endswith("|actual")]
    pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_rows", 200)
    print(key[["source", "series", "window", "ts_per_dec", "p_hr_pmk", "p_trend"]].to_string(index=False))
