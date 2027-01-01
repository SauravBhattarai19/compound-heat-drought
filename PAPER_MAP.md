# Where each result in the paper comes from

Every figure, table and supplementary item of the paper, with the code that makes it and the archived files it
reads. The data paths are those created by unzipping `paper_results.zip` from the data deposit
(doi:[10.5281/zenodo.25870432](https://doi.org/10.5281/zenodo.25870432)) in the repository root. Section A of the
[README](README.md#reproduce) has the commands. `analysis_data/MANIFEST.csv` describes every file.

- **Figures:** `python scripts/14_paper_figures.py [name ...]` draws them; the names are given below. The drawing
  code is `src/chd/revision_figures.py`. Supplementary Figs 2 and 8 come from `src/chd/nature_figures.py`.
- **Tables:** `analysis/paper_numbers/make_tex_tables.py` makes Tables 1–2. `make_si_tables.py` makes the
  Supplementary Tables.
- **Numbers in the text:** `analysis/paper_numbers/results_text_numbers.py` prints every number quoted in the
  Results.

## Main text

| Item | Shows | Code (figure name) | Reads | Made upstream by |
|---|---|---|---|---|
| Fig. 1 | Study design | `fig1` | `figures/manuscript/nature/cache/*`, `analysis_data/counterfactual_v2/detrended_cf_cubic.csv` | `scripts/11_tables_and_cache.py cache`; `analysis/precip_vs_demand/` |
| Fig. 2 | Maps of the change in compound, heatwave and drought months, with per-pixel significance | `fig2` | `cache/fields.nc`, `analysis_data/pixel_significance/pixel_tests_era5.npz` | `scripts/11`; `analysis/pixel_significance/pixel_tests.py` |
| Fig. 3 | The global land record | `fig3` | `analysis_data/paper_numbers/land_cells_1950_2025.npz`, `analysis_data/swap/era5_1950_2025_cells.npz` | `analysis/paper_numbers/land_cells.py`; `analysis/alternative_data/run_swap.py` |
| Fig. 4 | Compound months in the 44 AR6 land regions | `fig4` | `cache/regional_series.csv`, `analysis_data/paper_numbers/S1_units_era5.csv` | `scripts/11`; `analysis/paper_numbers/paper_tables.py` |
| Table 1 | The ten regions with the largest increase, plus South Asia | `make_tex_tables.py` | `S1_units_era5.csv`, `S2_units_across_W1*.csv` | `paper_tables.py` |
| Fig. 5 | Aridity organizes the increase through its drought component | `fig5` | `cache/fields.nc`, `cache/series.csv`, `S1_units_era5.csv`, `detrended_cf_cubic.csv`, `figures/manuscript/tables/{aridity_class_stats,aridity_driver_decomposition,regional_stats}.csv` | `paper_tables.py`; `analysis/precip_vs_demand/`; `scripts/11_tables_and_cache.py` |
| Table 2 | Compound, heatwave and drought months by aridity class | `make_tex_tables.py` | `S1_units_era5.csv`, `S2_units_across_W1*.csv`, `analysis_data/south_asia/hadisdh_scaled_units.csv` | `paper_tables.py`; `analysis/south_asia/hadisdh_scaled_units.py` |
| Fig. 6 | The 15 named-desert patches | `fig6` | `cache/fields.nc`, `cache/patches.json`, `S2_units_across_W1_summary.csv`, `analysis_data/text_checks/desert_vs_host.csv` | `paper_tables.py`; `analysis/text_checks/text_checks.py` |
| Fig. 7 | Exposure of cropland and people | `fig7` | `land_cells_1950_2025.npz`, `analysis_data/exposure/hyde35_population_cropland_1950_2025.nc`, `analysis_data/exposure/decomposition_by_unit.csv`, `analysis_data/text_checks/cropland_pop_sig.csv` | `analysis/exposure/`; `analysis/text_checks/text_checks.py` |
| Tables 3–4 | Data sets used | (text) | | |
| Results text | Every quoted number | `results_text_numbers.py` | the tables above plus `analysis_data/{modes,et0_drivers,exposure,pet_choice,pixel_significance}/` | as listed in `MANIFEST.csv` |

## Supplementary Information

| Item | Shows | Code | Reads | Made upstream by |
|---|---|---|---|---|
| Note 1, Table 2 | Onset order (heat- vs drought-leading) against its null | `src/chd/leading.py` via `scripts/11_tables_and_cache.py` | `figures/manuscript/tables/onset_order_null.csv` | `scripts/11` |
| Note 2, Fig. 1, Table 4 | Four against 24 hourly values a day, and a daily against a monthly evapotranspiration step | `S_sampling`; `make_si_tables.py` | `analysis_data/text_checks/sampling_full_{units,series,agreement}.csv`, `sampling_full_inputs.txt` | `analysis/sampling/` |
| Fig. 2 | Mean annual frequency maps | `S_mean` (`nature_figures`) | `cache/fields.nc` | `scripts/11` |
| Fig. 3 | ERA5 precipitation relative to gauge analyses | `S_drift` | `analysis_data/audit/era5_minus_gauge_{annual,tests}.csv` | `analysis/statistics/era5_precip_drift.py` |
| Fig. 4 | Late- against early-period regional frequency | `S_conv` | `S1_units_era5.csv` | `paper_tables.py` |
| Figs 5–6 | Heatwave and drought months by AR6 region | `S_heat`, `S_drought` | `cache/regional_series.csv`, `S1_units_era5.csv` | `scripts/11`; `paper_tables.py` |
| Fig. 7 | Annual compound frequency in the 15 desert patches | `S_desert` | `cache/patch_series.csv`, `cache/patches.json` | `scripts/11` |
| Fig. 8 | ENSO modulation with the trend removed | `S_enso` (`nature_figures`) | `cache/fields.nc`, `cache/enso_series.csv`, `figures/manuscript/tables/enso_global_stats.csv` | `scripts/11`, `scripts/11` |
| Table 1 | Every AR6 region | `make_si_tables.py` | `S1_units_era5.csv`, `S2_units_across_W1_summary.csv` | `paper_tables.py` |
| Table 3 | The 15 desert patches | `make_si_tables.py` | `S1`, `S2`, `cache/patches.json`, `desert_vs_host.csv` | `paper_tables.py`; `text_checks.py` |
| Table 5 | Aridity classes under alternative dryland classifications | `make_si_tables.py` | `analysis_data/text_checks/aridity_robust.csv` | `analysis/text_checks/text_checks.py` |
| Table 6 | Shape of the record and tests for a change of rate | `make_si_tables.py` | `analysis/record_shape/7_shape_models.csv` (in this repository), `analysis_data/same_window/{accel_W1_1951_2020,accel_W2_1983_2020,obs1deg_W1_accel}.csv` | `analysis/record_shape/shape_models.py`; `analysis/same_window/` |
| Table 7 | The record with alternative precipitation, evaporative-demand and temperature data; GHCN-Daily stations (caption) | `make_si_tables.py` | `analysis_data/same_window/{table_W1_1951_2020,table_W2_1983_2020,obs1deg_W1_table}.csv`, `analysis_data/africa/cpc_heat_check.csv`, `analysis_data/stations/heat_stations.csv` | `analysis/same_window/run_common.py`, `obs1deg_common.py`; `analysis/africa/`; `analysis/stations/` |
| Table 8 | Africa: compound and drought months with every precipitation data set | `make_si_tables.py` | `table_W2_1983_2020.csv` | `analysis/same_window/` |
| Table 9 | Africa: heatwave months against gauge-based temperature | `make_si_tables.py` | `analysis_data/africa/cpc_heat_check.csv` | `analysis/africa/` |
| Table 10 | Station support of the gauge-based precipitation analyses over Africa | `make_si_tables.py` | `analysis_data/gauge_support/support_by_region.csv` | `analysis/gauge_support/` |
| Table 11 | Parts of the change carried by evaporative demand, precipitation and heatwave months | `make_si_tables.py` | `detrended_cf_cubic.csv` | `analysis/precip_vs_demand/detrended_counterfactual.py` |
| Table 12 | What changed evaporative demand | `make_si_tables.py` | `analysis_data/et0_drivers/et0_driver_trends.csv` | `analysis/et0_drivers/` |
| Table 13 | ERA5's humidity trends against homogenised stations | `make_si_tables.py` | `analysis_data/south_asia/hadisdh_{compare_units,scaled_units}.csv` | `analysis/south_asia/` |
| Table 14 | Six modes of climate variability | `make_si_tables.py` | `analysis_data/modes/*.csv` | `analysis/climate_modes/modes.py` |
| Table 15 | Exposure of people | `make_si_tables.py` | `analysis_data/exposure/{decomposition_by_unit,exposure_summary,isimip_vs_hyde}.csv`, `S2_units_across_W1.csv` | `analysis/exposure/` |

## Numbers quoted in the Methods

| Statement | File | Made by |
|---|---|---|
| False-positive rates of the period-change, trend and per-pixel tests | `analysis_data/audit/size_check_ols.csv`, `size_check_period_diff.csv`, `size_check.csv` | `analysis/statistics/size_check_ols.py`, `size_check_period_diff.py`, `size_check.py` |
| Land shares with a significant increase (false-discovery rate 10%) | `analysis_data/pixel_significance/land_shares.csv` | `analysis/pixel_significance/pixel_tests.py` |
| FAO-56 ET0 against ERA5 potential evaporation and CRU TS PET | `analysis_data/pet_choice/pet_by_class.csv` | `analysis/pet_choice/pet_compare.py` |
| Linear instead of cubic detrending | `analysis_data/counterfactual_v2/detrended_cf_linear.csv` | `analysis/precip_vs_demand/detrended_counterfactual.py linear` |
| GHCN-Daily station checks (2,915 stations, US networks) | `analysis_data/stations/heat_stations.csv` | `analysis/stations/station_heat.py` |
| SPEI fit against the independent `lmoments3` library | printed | `analysis/spei_validation/spei_vs_lmoments3.py` |
| FAO-56 worked examples (17, monthly; 18, daily) | printed | `tests/test_pet.py` |
| Variance shares of P and PET, drought odds in heatwave months, persistence (Supplementary Note 1) | printed | `analysis/paper_numbers/methods_numbers.py` |
