"""ERA5 monthly-mean potential evaporation (pev) and evaporation (e), 1950-2025, for R2's
'why not ERA5 PET/ET directly' -- compared against our FAO-56 PM ET0 in drylands."""
import cdsapi
from pathlib import Path
out = Path(__file__).resolve().parents[2] / "analysis_data" / "era5_pev" / "era5_monthly_pev_e_1950_2025.nc"
out.parent.mkdir(parents=True, exist_ok=True)
cdsapi.Client().retrieve("reanalysis-era5-single-levels-monthly-means", {
    "product_type": ["monthly_averaged_reanalysis"],
    "variable": ["potential_evaporation", "evaporation"],
    "year": [str(y) for y in range(1950, 2026)],
    "month": [f"{m:02d}" for m in range(1, 13)],
    "time": ["00:00"],
    "data_format": "netcdf", "download_format": "unarchived",
}, str(out))
print("DONE", out)
