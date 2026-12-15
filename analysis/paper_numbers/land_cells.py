"""Compact per-land-cell inputs of the revised figures, so they can be redrawn from the archived data (2026-12-14).

The figure code (src/chd/revision_figures.py) needs, per ERA5 analysis-land cell: the cell index, the aridity index,
the AR6 region, and the annual heatwave-month count, plus HYDE 3.5 annual population and cropland. They were read
from two large input caches (cache/era5_land.npz, 1.9 GB; cache/hyde35_land.npz, 0.4 GB). This script writes the
same arrays, unchanged, to two small files that are archived with the paper:

    analysis_data/paper_numbers/land_cells_1950_2025.npz
        cell (N,) int64       flattened index into the 721 x 1440 ERA5 grid (latitude 90 -> -90, longitude -180 -> 179.75)
        lat (721,), lon (1440,)
        ai (N,) float32       aridity index P/PET (ERA5, 1950-2025)
        ar6 (N,) float64      IPCC AR6 land-region index (NaN outside every region)
        heat (76, N) uint8    heatwave months per year, 1950-2025
    analysis_data/exposure/hyde35_population_cropland_1950_2025.nc
        pop, cropland (year, latitude, longitude) float32: HYDE 3.5 population (persons per cell) and cropland area
        (km2 per cell), conservatively regridded to the ERA5 0.25-deg grid (prep_hyde.py); NaN outside analysis land.

Run from the repo root after alternative_data/prep_era5.py and exposure/prep_hyde.py:
    python3 analysis/paper_numbers/land_cells.py
"""
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
DR = ROOT / "analysis_data"
YEARS = np.arange(1950, 2026)

E = np.load(DR / "cache/era5_land.npz")
HY = np.load(DR / "cache/hyde35_land.npz")
assert np.array_equal(HY["years"], YEARS)
cell = E["cell"]
heat = E["heat"].reshape(YEARS.size, 12, -1).sum(1)
assert heat.max() <= 12 and heat.min() >= 0
np.savez_compressed(DR / "paper_numbers/land_cells_1950_2025.npz", cell=cell, lat=E["lat"], lon=E["lon"],
                    ai=E["ai"], ar6=E["ar6"], heat=heat.astype(np.uint8))

ds = xr.Dataset(coords=dict(year=YEARS, latitude=E["lat"], longitude=E["lon"]))
meta = {"pop": ("HYDE 3.5 population", "persons per grid cell"),
        "cropland": ("HYDE 3.5 cropland area", "km2 per grid cell")}
for v, (name, units) in meta.items():
    g = np.full((YEARS.size, E["lat"].size * E["lon"].size), np.nan, np.float32)
    g[:, cell] = HY[v]
    ds[v] = (("year", "latitude", "longitude"), g.reshape(YEARS.size, E["lat"].size, E["lon"].size),
             dict(long_name=name, units=units))
ds.attrs = dict(
    title="HYDE 3.5 annual population and cropland on the ERA5 0.25-deg grid, 1950-2025",
    source="HYDE 3.5 (Klein Goldewijk et al. 2017; baseline scenario gbc2025_7apr_base, 5 arc-minutes), "
           "Utrecht University, Creative Commons Attribution licence",
    regridding="conservative: each HYDE pixel split into 2x2 sub-pixels and block-summed onto the ERA5 cells, "
               "so totals are preserved",
    domain="values only on the analysis-land cells (land excluding Antarctica); NaN elsewhere",
)
ds.to_netcdf(DR / "exposure/hyde35_population_cropland_1950_2025.nc",
             encoding={v: dict(zlib=True, complevel=4, shuffle=True, chunksizes=(1, 721, 1440)) for v in meta})
print("wrote paper_numbers/land_cells_1950_2025.npz and exposure/hyde35_population_cropland_1950_2025.nc")
