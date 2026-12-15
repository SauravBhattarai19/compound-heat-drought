"""E step 1: cache the submitted monthly compound flag (L5, HW 1961-1990, SPEI-1, calib 1950-2025) on the
ERA5 analysis-land cells -> analysis_data/cache/compound_monthly_land.npz (bool (912, N)).
Check: annual sums must equal the annual counts of the swap sanity run (era5_1950_2025_cells.npz)."""
import sys
from pathlib import Path
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import config as C
E = np.load(ROOT / "analysis_data/cache/era5_land.npz")
da = xr.open_zarr(C.compound_zarr(C.HW_BASELINES["1961_1990"], 1, C.SPEI_CALIB_PERIODS["1950_2025"]))["compound"]
out = np.empty((da.shape[0], E["cell"].size), bool)
for i in range(0, da.shape[0], 96):
    v = da[i:i + 96].values.reshape(-1, 721 * 1440)[:, E["cell"]]
    out[i:i + 96] = np.nan_to_num(v) > 0.5
ann = out.reshape(76, 12, -1).sum(1)
ref = np.load(ROOT / "analysis_data/swap/era5_1950_2025_cells.npz")["compound"]
print("max |annual L5 - swap sanity run| =", int(np.abs(ann.astype(int) - ref.astype(int)).max()),
      "; cells differing:", int((ann != ref).any(0).sum()))
np.savez(ROOT / "analysis_data/cache/compound_monthly_land.npz", compound=out, time=E["time"])
