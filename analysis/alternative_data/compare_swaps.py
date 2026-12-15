"""Step 4: compare each precipitation swap with its ERA5 reference (same window, same cells).

For every pair and group (land, aridity classes, drylands, selected AR6 regions) and variable
(compound, drought; heat is identical by construction) reports:
  early/late means and % change (first vs last 30 years of the window, or 1950-79 vs 1996-2025),
  Theil-Sen trend 1979-end (/decade) with Hamed-Rao p, full-window Theil-Sen,
  the hyper-arid/humid compound-trend ratio, and for compound/drought the P-only and PET-only
  counterfactual trends (what carries the trend), plus acceleration tests on the land series
  (quadratic term with AR(1) errors; sup-F hinge with linear+AR(1) bootstrap null).
Output: analysis_data/swap/compare_<pair>.csv and a printed digest.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

ROOT = Path(__file__).resolve().parents[2]
SW = ROOT / "analysis_data" / "swap"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "record_shape"))

PAIRS = {
    "cruP_vs_era5": ("cruP_era5PET_1950_2025", "era5_1950_2025"),
    "cruPcruPET_vs_era5": ("cruP_cruPET_1950_2025", "era5_1950_2025"),
    "gpccP_vs_era5": ("gpccP_era5PET_1950_2020", "era5_1950_2020"),
    "chirpsP_vs_era5": ("chirpsP_era5PET_1981_2025", "era5_1981_2025_chirpsmask"),
    "cruP_vs_era5_1981": ("cruP_era5PET_1981_2025", "era5_1981_2025"),
}
GROUPS = ["land", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands",
          "SAS", "SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MED", "WNA", "SSA", "EAS",
          "NES", "SAM", "NAU", "SAU", "WCA", "ARP", "EAU"]


def ts(y, x):
    return pmk.sens_slope(np.asarray(y, float)).slope * 10


def hr(y):
    try:
        return pmk.hamed_rao_modification_test(np.asarray(y, float)).p
    except Exception:
        return np.nan


def stats(df, g, v, key="actual"):
    c = f"{g}|{v}|{key}"
    if c not in df:
        return {}
    y = df[c]; yrs = df.index.values
    n = len(yrs)
    e0, e1 = (1950, 1979) if yrs[0] == 1950 and yrs[-1] >= 2025 else (yrs[0], yrs[0] + min(29, n // 2 - 1))
    l0, l1 = (1996, 2025) if yrs[-1] >= 2025 and yrs[0] == 1950 else (yrs[-1] - min(29, n // 2 - 1), yrs[-1])
    em, lm = y.loc[e0:e1].mean(), y.loc[l0:l1].mean()
    k = yrs >= 1979
    return {"early": em, "late": lm, "pct_change": 100 * (lm - em) / em if em else np.nan,
            "ts_1979_end": ts(y[k], yrs[k]), "hr_p_1979_end": hr(y[k]),
            "ts_full": ts(y, yrs), "hr_p_full": hr(y)}


def main():
    from trend_acceleration_tests import sup_f, ar1_fit, ar1_noise, glsar  # reuse battery
    import statsmodels.regression.linear_model as lm  # noqa: F401
    digest = []
    for pair, (a, b) in PAIRS.items():
        fa, fb = SW / f"{a}_series.csv", SW / f"{b}_series.csv"
        if not (fa.exists() and fb.exists()):
            print("skip", pair); continue
        A, B = pd.read_csv(fa, index_col=0), pd.read_csv(fb, index_col=0)
        rows = []
        for g in GROUPS:
            for v in ("compound", "drought"):
                for key in ("actual", "P_only", "PET_only"):
                    sa, sb = stats(A, g, v, key), stats(B, g, v, key)
                    if not sa:
                        continue
                    r = {"group": g, "var": v, "key": key}
                    r.update({f"swap_{k}": x for k, x in sa.items()})
                    r.update({f"era5_{k}": x for k, x in sb.items()})
                    if key == "actual":
                        r["r_annual"] = np.corrcoef(A[f"{g}|{v}|actual"], B[f"{g}|{v}|actual"])[0, 1]
                    rows.append(r)
        df = pd.DataFrame(rows)
        # acceleration on the land series (1979-end) for both
        for lab, D in (("swap", A), ("era5", B)):
            for v in ("compound", "drought"):
                y = D[f"land|{v}|actual"]; y = y[y.index >= 1979].values.astype(float)
                t = np.arange(len(y), dtype=float) + 1979
                X = np.column_stack([np.ones_like(t), t - t.mean(), (t - t.mean()) ** 2])
                g, _ = glsar(y, X)
                F, tb = sup_f(y, t)
                from statsmodels.regression.linear_model import OLS
                lin = OLS(y, np.column_stack([np.ones_like(t), t - t[0]])).fit()
                phi, sig = ar1_fit(lin.resid)
                Fb = np.array([sup_f(lin.fittedvalues + ar1_noise(len(y), phi, sig), t)[0] for _ in range(1000)])
                digest.append({"pair": pair, "data": lab, "var": v, "quad_p_AR1": g.pvalues[2],
                               "supF_break": tb, "supF_p": (1 + (Fb >= F).sum()) / 1001})
        df.to_csv(SW / f"compare_{pair}.csv", index=False)
        pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format, "display.max_rows", 200)
        print(f"\n===== {pair}: {a} vs {b}")
        core = df[(df.key == "actual") & df.group.isin(["land", "hyper-arid", "arid", "semi-arid",
                                                         "dry sub-humid", "humid", "drylands"])]
        print(core[["group", "var", "swap_pct_change", "era5_pct_change", "swap_ts_1979_end",
                    "era5_ts_1979_end", "swap_hr_p_1979_end", "swap_ts_full", "era5_ts_full", "r_annual"]].to_string(index=False))
        att = df[(df["var"] == "drought") & df.group.isin(["land", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid"])]
        print(att.pivot(index="group", columns="key", values="swap_ts_full").add_prefix("swap_").join(
              att.pivot(index="group", columns="key", values="era5_ts_full").add_prefix("era5_")).to_string())
        reg = df[(df.key == "actual") & (df["var"] == "compound") & ~df.group.isin(
            ["land", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands"])]
        print(reg[["group", "swap_ts_1979_end", "era5_ts_1979_end", "swap_pct_change", "era5_pct_change", "r_annual"]].to_string(index=False))
        ha = df[(df.key == "actual") & (df["var"] == "compound")].set_index("group")
        for col in ("swap_ts_full", "era5_ts_full", "swap_ts_1979_end", "era5_ts_1979_end"):
            print(f"  hyper-arid/humid compound {col}: {ha.loc['hyper-arid', col] / ha.loc['humid', col]:.2f}")
    if digest:
        dg = pd.DataFrame(digest).drop_duplicates()
        dg.to_csv(SW / "compare_acceleration.csv", index=False)
        print("\n===== acceleration (land, 1979-end)\n", dg.to_string(index=False))


if __name__ == "__main__":
    main()
