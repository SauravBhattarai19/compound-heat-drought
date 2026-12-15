"""A step 6 (extra check): the named-desert result ("9 of 15 named-desert patches show significant
increases", submitted) under every precipitation data set.

Patches: exactly the submitted ones (manuscript_figures._build_dryland_patches: largest connected
Koppen-B chunk per Natural-Earth named desert, >= 300 px). Per patch and data set: cos-lat weighted
annual compound series from the swap cells (analysis_data/swap/<exp>_cells.npz), Theil-Sen trend,
Hamed-Rao p (the submitted criterion; verified against figures/manuscript/tables/dryland_patch_stats.csv
for ERA5). CHIRPS covers 60S-60N and 1981-2025 only.
Output: analysis_data/swap/desert_patches_across_datasets.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pymannkendall as pmk

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import manuscript_figures as mf

ctx = mf._Ctx()
patches, _ = mf._build_dryland_patches(ctx)
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
pos = np.full(721 * 1440, -1); pos[E["cell"]] = np.arange(E["cell"].size)
lat2 = np.repeat(E["lat"], E["lon"].size)
SW = ROOT / "analysis_data" / "swap"
EXPS = {"ERA5": "era5_1950_2025", "CRU-P": "cruP_era5PET_1950_2025", "CRU-full": "cruP_cruPET_1950_2025",
        "GPCC-P(to2020)": "gpccP_era5PET_1950_2020", "ERA5(to2020)": "era5_1950_2020",
        "CHIRPS-P(1981-)": "chirpsP_era5PET_1981_2025", "ERA5(1981-,CHIRPS cells)": "era5_1981_2025_chirpsmask",
        "ERA5 pev-PET": "era5P_pevPET_1950_2025"}
sub = pd.read_csv(ROOT / "figures/manuscript/tables/dryland_patch_stats.csv").set_index("name")
rows = []
for lab, ex in EXPS.items():
    d = np.load(SW / f"{ex}_cells.npz"); A = d["compound"].astype(float); use = d["use"]; yrs = d["years"]
    for p in patches:
        flat = np.flatnonzero(p["mask"].ravel())
        li = pos[flat]; li = li[li >= 0]; li = li[use[li]]
        if li.size < 0.5 * flat.size:
            continue
        w = np.cos(np.deg2rad(lat2[E["cell"][li]]))
        s = A[:, li] @ w / w.sum()
        k = yrs >= 1979
        rows.append(dict(data=lab, desert=p["name"], ts_full=pmk.sens_slope(s).slope * 10,
                         hr_p=pmk.hamed_rao_modification_test(s).p, ts79=pmk.sens_slope(s[k]).slope * 10,
                         submitted_ts=sub.loc[p["name"], "trend_per_decade"], submitted_hr_p=sub.loc[p["name"], "hamed_rao_p"]))
df = pd.DataFrame(rows)
df["sig_increase"] = (df.hr_p < 0.05) & (df.ts_full > 0)
df.to_csv(SW / "desert_patches_across_datasets.csv", index=False)
pd.set_option("display.width", 220, "display.float_format", "{:.3g}".format)
e = df[df.data == "ERA5"]
print("CHECK ERA5 vs submitted table: max |trend diff| =", float((e.ts_full - e.submitted_ts).abs().max()),
      "; submitted sig count =", int(((e.submitted_hr_p < 0.05) & (e.submitted_ts > 0)).sum()), "of", len(e))
print(df.groupby("data").agg(n=("desert", "size"), n_sig_increase=("sig_increase", "sum")).to_string())
print(df.pivot(index="desert", columns="data", values="ts_full").round(3).to_string())
print(df.pivot(index="desert", columns="data", values="sig_increase").to_string())
