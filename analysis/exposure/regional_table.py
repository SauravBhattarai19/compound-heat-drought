"""Regional exposure table across hazard data sets (cited in FINDINGS.md): per AR6 region, HYDE-dynamic
population share (late period), share of the net exposure rise, and per-person trend since 1979.
Reads analysis_data/exposure/regions_<exp>.csv written by exposure.py."""
from pathlib import Path
import pandas as pd

E = Path(__file__).resolve().parents[2] / "analysis_data" / "exposure"
SEL = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG", "SAS", "EAS", "SEA", "WCE", "NEU", "ENA", "CNA", "WNA", "MED", "SAM", "NES"]
EXPS = ["era5_1950_2025", "cruP_era5PET_1950_2025", "gpccP_era5PET_1950_2020", "era5_1950_2020",
        "chirpsP_era5PET_1981_2025", "era5_1981_2025_chirpsmask"]
out = {}
for t in EXPS:
    d = pd.read_csv(E / f"regions_{t}.csv").set_index("region")
    out[(t, "dE_share")] = d.dE_share
    out[(t, "f_ts79")] = d.f_ts_1979
df = pd.DataFrame(out).loc[SEL]
df.insert(0, "pop_share", pd.read_csv(E / "regions_era5_1950_2025.csv").set_index("region").pop_share_late.loc[SEL])
pd.set_option("display.width", 250)
print(df.round(3).to_string())
df.round(4).to_csv(E / "regional_table_across_hazards.csv")
