# The record with alternative precipitation and evaporative demand

Run every script from the repository root, e.g. `python analysis/alternative_data/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `prep_era5.py` | ERA5 P, PET and heatwave months on the analysis-land cells, from the pipeline stores | `cache/era5_land.npz` (1.9 GB) | input to the folders below |
| `prep_alt.py {cru_pre, cru_pet, gpcc, chirps, tamsat}` | Regrids an alternative monthly data set onto the ERA5 land cells | `cache/<name>_land.npz` | input |
| `run_swap.py [experiment ...]` | SPEI-1, drought and compound months with P and/or PET from another data set (16 experiments, e.g. `cruP_era5PET_1950_2025`). `era5_1950_2025` reproduces the paper's ERA5 series | `swap/<experiment>_cells.npz`, `_series.csv` | Figs 1, 3–7 (`era5_1950_2025_cells.npz`); input to `same_window/`, `exposure/`, `africa/` |
| `desert_patches.py` | The 15 desert patches under every precipitation data set | `swap/desert_patches_across_datasets.csv` | supporting |
| `compare_swaps.py` | Each experiment against ERA5 on its own window | `swap/compare_*.csv` | supporting (replaced by `same_window/`) |
| `cru_station_support.py` | CRU TS station support by region and decade | printed | supporting (see `gauge_support/`) |
