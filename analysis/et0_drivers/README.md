# Drivers of evaporative demand

Run every script from the repository root, e.g. `python analysis/et0_drivers/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `et0_drivers_aridity.py extract` | Daily humidity, pressure and temperature on a regular 0.5°-spaced subsample of land cells, for `south_asia/`. Needs `sampling/follow_land.py` | `et0_drivers/l1_*.npy` (large cache) | input |
| `et0_drivers_aridity.py compute` | Monthly-step ET0 (with soil heat flux, needs `sampling/prep_24h.py PET`), drought and compound months with each driver's low-frequency change removed | `et0_drivers/*.csv` | Supplementary Table 12; Results |
| `et0_drivers_aridity.py trends` | The OLS trends of those series | `et0_drivers/et0_driver_trends.csv` | Supplementary Table 12 |
