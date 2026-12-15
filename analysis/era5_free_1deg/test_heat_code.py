"""TEST 1: common.heat_months() must reproduce the pipeline's ERA5 heatwave months (L5 `heat`,
baseline 1961-1990) exactly at 0.25 deg, on a test block of cells, from the same tasmax cache.
Also TEST 2: to_1deg() on a constant field returns the constant and coverage 1, and conserves
a linear-in-latitude field at the centre."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).parent))
import config as C
from common import heat_months, stencil_rows_cols, to_1deg

d = ROOT / ".tasmax_cache" / "1950_2025"
tx = np.load(d / "tx.npy", mmap_mode="r")
times = np.load(d / "times_ns.npy").astype("datetime64[ns]")
rng = np.random.default_rng(0)
# a mixed test block: Sahara, India, US, Siberia, Amazon edge (rows, cols of the 0.25 grid)
blocks = [(240, 840), (280, 1030), (200, 330), (100, 1100), (370, 480)]
ok_all = True
L5 = xr.open_zarr(C.compound_zarr(C.HW_BASELINES["1961_1990"], 1, C.SPEI_CALIB_PERIODS["1950_2025"]))["heat"]
for r0, c0 in blocks:
    sub = np.ascontiguousarray(tx[:, r0:r0 + 6, c0:c0 + 6]).reshape(tx.shape[0], -1)
    hw, months, _ = heat_months(sub, times)
    ref = L5[:, r0:r0 + 6, c0:c0 + 6].values.reshape(len(months), -1).astype(bool)
    mism = (hw != ref).sum()
    print(f"block ({r0},{c0}): {hw.size} cell-months, mismatches {mism}, hw share {hw.mean():.3f}")
    ok_all &= mism == 0
print("TEST 1 (exact reproduction of pipeline heat months):", "PASS" if ok_all else "FAIL")

lat25 = np.linspace(90, -90, 721); lon25 = -180 + 0.25 * np.arange(1440)
lat1 = np.arange(-89.5, 90, 1.0); lon1 = np.arange(-179.5, 180, 1.0)
R, Cc = stencil_rows_cols(lat1, lon1, lat25, lon25)
const = np.full((721, 1440), 3.0)
m, cov = to_1deg(const, R, Cc, lat25)
lin = np.repeat(lat25[:, None], 1440, 1)
ml, _ = to_1deg(lin, R, Cc, lat25)
print("TEST 2 const:", np.allclose(m, 3.0), np.allclose(cov, 1.0),
      " linear-lat max |err| (deg):", float(np.abs(ml - lat1[:, None]).max()))
