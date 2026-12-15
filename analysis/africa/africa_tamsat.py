"""J step 1: Africa recheck -- compound/drought trends on TAMSAT cells (1983-2025) for TAMSAT, CHIRPS, CRU-P,
ERA5 (and GPCC/ERA5 to 2020), all with ERA5 PET and identical cells. Output analysis_data/swap/africa_tamsat_compare.csv"""
from pathlib import Path
import pandas as pd, pymannkendall as pmk
SW = Path(__file__).resolve().parents[2] / "analysis_data" / "swap"
EX = {"TAMSAT": "tamsatP_era5PET_1983_2025", "CHIRPS": "chirpsP_era5PET_1983_2025_tamsatmask", "CRU-P": "cruP_era5PET_1983_2025_tamsatmask",
      "ERA5": "era5_1983_2025_tamsatmask", "GPCC(to2020)": "gpccP_era5PET_1983_2020_tamsatmask", "ERA5(to2020)": "era5_1983_2020_tamsatmask"}
G = ["land", "drylands", "humid", "SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
rows = []
for lab, ex in EX.items():
    d = pd.read_csv(SW / f"{ex}_series.csv", index_col=0)
    for g in G:
        for v in ("compound", "drought"):
            c = f"{g}|{v}|actual"
            if c in d:
                y = d[c].values
                rows.append(dict(data=lab, group=g, var=v, trend=pmk.sens_slope(y).slope * 10, hr_p=pmk.hamed_rao_modification_test(y).p))
df = pd.DataFrame(rows); df.to_csv(SW / "africa_tamsat_compare.csv", index=False)
pd.set_option("display.width", 200, "display.float_format", "{:.3g}".format)
print(df[df["var"] == "compound"].pivot(index="group", columns="data", values="trend").to_string())
print(df[df["var"] == "drought"].pivot(index="group", columns="data", values="trend").to_string())
