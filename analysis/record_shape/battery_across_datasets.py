"""B step 2: the statistics battery on every alternative land-mean series (R1 statistics x data sets).

Series (land mean, annual compound or drought months):
  0.25 deg (analysis A): ERA5 1950-2025, CRU-P, CRU-full 1950-2025, GPCC-P + ERA5 ref 1950-2020,
                         CHIRPS-P + ERA5 ref (same cells) 1981-2025
  1 deg (analysis H):    ERA5xERA5, BExERA5, BExCRU, BExGPCC/CRU-PET (1951-2023/2020)
Tests per series: Theil-Sen vs OLS slope (full window); BIC linear vs quadratic vs hinge (AR(1)
errors) over the full window; acceleration within 1979-end (quadratic AR(1) p; sup-F with
linear+AR(1) bootstrap p and break year); Pettitt p vs white noise and vs linear+AR(1) null.
Output: analysis/record_shape/5_battery_across_datasets.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from trend_acceleration_tests import sup_f, ar1_fit, ar1_noise, glsar, hinge_X, pettitt_K
from statsmodels.regression.linear_model import OLS

SW = ROOT / "analysis_data" / "swap"; OB = ROOT / "analysis_data" / "obs1deg"
NB = 1000
S = {}
for lab, ex in [("ERA5", "era5_1950_2025"), ("CRU-P", "cruP_era5PET_1950_2025"), ("CRU-full", "cruP_cruPET_1950_2025"),
                ("GPCC-P", "gpccP_era5PET_1950_2020"), ("ERA5(to2020)", "era5_1950_2020"),
                ("CHIRPS-P", "chirpsP_era5PET_1981_2025"), ("ERA5(CHIRPS cells,1981-)", "era5_1981_2025_chirpsmask")]:
    d = pd.read_csv(SW / f"{ex}_series.csv", index_col=0)
    for v in ("compound", "drought"):
        S[(lab, v)] = d[f"land|{v}|actual"]
ls = pd.read_csv(OB / "land_series.csv", index_col=0)
for c in ls.columns:
    h, v = c.split("|")
    nm = {"e5xe5": "1deg ERA5xERA5", "bexe5": "1deg BExERA5", "e5xcru": "1deg ERA5xCRU", "bexcru": "1deg BExCRU (no ERA5)",
          "e5xgpcc_cruPET": "1deg ERA5xGPCC", "bexgpcc_cruPET": "1deg BExGPCC (no ERA5)", "e5": "1deg ERA5", "be": "1deg Berkeley"}.get(h, h)
    S[(nm, v)] = ls[c].dropna()

rng = np.random.default_rng(7)
rows = []
for (lab, v), s in S.items():
    y = s.values.astype(float); t = s.index.values.astype(float); n = len(y)
    X = np.column_stack([np.ones(n), t - t[0]])
    rec = dict(series=lab, var=v, years=f"{int(t[0])}-{int(t[-1])}",
               theilsen_dec=pmk.sens_slope(y).slope * 10, ols_dec=OLS(y, X).fit().params[1] * 10,
               hamedrao_p=pmk.hamed_rao_modification_test(y).p)
    if t[0] <= 1960:                                       # shape of the full record only for long series
        gl, _ = glsar(y, X)
        gq, _ = glsar(y, np.column_stack([np.ones(n), t - t.mean(), (t - t.mean()) ** 2]))
        F, tb = sup_f(y, t)
        gh, _ = glsar(y, hinge_X(t, tb - 0.5))
        rec.update(bic_linear=gl.bic, bic_quadratic=gq.bic, bic_hinge=gh.bic + np.log(n), hinge_year=tb)
    k = t >= 1979
    yk, tk = y[k], t[k]
    gq2, _ = glsar(yk, np.column_stack([np.ones(len(yk)), tk - tk.mean(), (tk - tk.mean()) ** 2]))
    F, tb = sup_f(yk, tk)
    lin = OLS(yk, np.column_stack([np.ones(len(yk)), tk - tk[0]])).fit()
    phi, sig = ar1_fit(lin.resid)
    Fb = np.array([sup_f(lin.fittedvalues + ar1_noise(len(yk), phi, sig), tk)[0] for _ in range(NB)])
    rec.update(trend79_dec=pmk.sens_slope(yk).slope * 10, accel_quad_p=gq2.pvalues[2], accel_supF_p=(1 + (Fb >= F).sum()) / (NB + 1),
               accel_break=tb)
    K, kk = pettitt_K(y)
    linf = OLS(y, X).fit(); ph, sg = ar1_fit(linf.resid)
    Kb = np.array([pettitt_K(linf.fittedvalues + ar1_noise(n, ph, sg))[0] for _ in range(NB)])
    rec.update(pettitt_year=int(t[kk + 1]), pettitt_p_white=min(1.0, 2 * np.exp(-6 * K ** 2 / (n ** 3 + n ** 2))),
               pettitt_p_vs_trend=(1 + (Kb >= K).sum()) / (NB + 1))
    rows.append(rec)
    print("done", lab, v, flush=True)
df = pd.DataFrame(rows)
df.to_csv(HERE / "5_battery_across_datasets.csv", index=False)
pd.set_option("display.width", 260, "display.float_format", "{:.3g}".format, "display.max_rows", 100)
print(df.to_string(index=False))
