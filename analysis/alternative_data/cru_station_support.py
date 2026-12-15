"""CRU TS 4.10 precipitation station support by AR6 region and decade (cited in FINDINGS.md).

Share of months (cos-lat weighted over the region) in which a 0.5-deg cell has >= 1 contributing
station (`stn` > 0). Where it is 0, CRU relaxes to climatology, which damps trends.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import regions

ds = xr.open_dataset(ROOT / "analysis_data/cru_ts4.10/cru_ts4.10.1901.2025.pre.dat.nc").sel(time=slice("1950", "2025"))
st = ds["stn"] > 0
like = xr.DataArray(np.zeros((ds.lat.size, ds.lon.size)), coords={"latitude": ds.lat.values, "longitude": ds.lon.values},
                    dims=("latitude", "longitude"))
r = regions.ar6_land_regions(like).values
tab = regions.ar6_region_table().set_index("abbrev")
w = np.cos(np.deg2rad(ds.lat.values))[:, None] * np.ones((1, ds.lon.size))
dec = st.groupby(st.time.dt.year // 10 * 10).mean("time").values
out = {}
for ab in ["WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "SAH", "SAS", "EAS", "WNA", "MED", "NAU", "EAU"]:
    m = r == tab.loc[ab, "region_index"]
    out[ab] = [(d[m] * w[m]).sum() / w[m].sum() for d in dec]
print(pd.DataFrame(out, index=[f"{d}s" for d in range(1950, 2030, 10)]).round(2).T.to_string())
