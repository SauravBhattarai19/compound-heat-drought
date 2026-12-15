# Drivers of evaporative demand

Run every script from the repository root, e.g. `python analysis/et0_drivers/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `et0_drivers_aridity.py extract` | Reads the daily drivers of ET0 (T<sub>max</sub>, T<sub>min</sub>, shortwave and longwave radiation, wind, humidity, pressure) on a regular 0.5°-spaced subsample of land cells from the pipeline's L1 stores. Slow | `et0_drivers/l1_*.npy` (large cache) | input |
| `et0_drivers_aridity.py compute` | ET0, drought and compound months with each driver's low-frequency change removed | `et0_drivers/*.csv` | Supplementary Table 10; Results |
| `et0_drivers_aridity.py trends` | The OLS trends of those series | `et0_drivers/et0_driver_trends.csv` | Supplementary Table 10 |
