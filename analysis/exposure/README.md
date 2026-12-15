# Cropland and population exposure

Run every script from the repository root, e.g. `python analysis/exposure/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `prep_hyde.py` | HYDE 3.5 population and cropland onto the ERA5 land cells (conservative regridding) | `cache/hyde35_land.npz` | input |
| `exposure.py` | Exposure (person-months per year) with annual, fixed-2025 and LandScan-fixed population, for every hazard data set | `exposure/exposure_summary.csv`, `series_*.csv`, `regions_*.csv` | Supplementary Table 12; Results |
| `exposure_decomposition.py` | Split of each unit's exposure change into hazard, population and interaction parts, plus the symmetric two-way split | `exposure/decomposition_by_unit.csv` | Fig. 7; Supplementary Table 12 |
| `isimip_crosscheck.py` | Exposure with ISIMIP3a population instead of HYDE 3.5 | `exposure/isimip_vs_hyde.csv` | Supplementary Table 12 |
| `regional_table.py` | Regional exposure across hazard data sets | `exposure/regional_table_across_hazards.csv` | supporting |
