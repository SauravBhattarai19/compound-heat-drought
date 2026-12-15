# FAO-56 ET0 against other measures of evaporative demand

Run every script from the repository root, e.g. `python analysis/pet_choice/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `prep_pev.py` | ERA5 monthly potential evaporation and evaporation onto the land cells (mm per month) | `cache/era5_pev_land.npz`, `era5_e_land.npz` | input |
| `pet_compare.py` | FAO-56 ET0 against ERA5 potential evaporation, CRU TS PET and ERA5 evaporation, by aridity class | `pet_choice/pet_by_class.csv` | Methods |
| `spei_pev_compare.py` | Drought and compound series with potential evaporation instead of ET0 (run after `run_swap.py era5P_pevPET_1950_2025`) | `pet_choice/spei_with_pev_vs_et0.csv` | supporting (the ERA5-pev record is in Supplementary Table 7) |
