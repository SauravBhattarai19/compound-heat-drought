"""I step 3: compare SPEI-1 drought/compound series built with ERA5 pev vs FAO-56 ET0 (run after
run_swap.py era5P_pevPET_1950_2025). Output analysis_data/pet_choice/spei_with_pev_vs_et0.csv"""
from pathlib import Path
import pandas as pd
import pymannkendall as pmk

R = Path(__file__).resolve().parents[2] / "analysis_data"
A = pd.read_csv(R / "swap/era5P_pevPET_1950_2025_series.csv", index_col=0)
B = pd.read_csv(R / "swap/era5_1950_2025_series.csv", index_col=0)
yrs = A.index.values; k = yrs >= 1979
rows = []
for g in ["land", "hyper-arid", "arid", "semi-arid", "dry sub-humid", "humid", "drylands"]:
    for v in ["drought", "compound"]:
        r = {"group": g, "var": v}
        for lab, D in (("pev", A), ("ET0", B)):
            y = D[f"{g}|{v}|actual"].values
            r[f"{lab}_ts_full"] = pmk.sens_slope(y).slope * 10
            r[f"{lab}_ts79"] = pmk.sens_slope(y[k]).slope * 10
            r[f"{lab}_pct"] = 100 * (y[-30:].mean() / y[:30].mean() - 1)
            if v == "drought":
                r[f"{lab}_PETonly"] = pmk.sens_slope(D[f"{g}|drought|PET_only"].values).slope * 10
                r[f"{lab}_Ponly"] = pmk.sens_slope(D[f"{g}|drought|P_only"].values).slope * 10
        rows.append(r)
df = pd.DataFrame(rows); df.to_csv(R / "pet_choice/spei_with_pev_vs_et0.csv", index=False)
pd.set_option("display.width", 250, "display.float_format", "{:.3g}".format); print(df.to_string(index=False))
