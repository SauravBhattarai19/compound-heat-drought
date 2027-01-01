# Analyses

Each folder holds the scripts for one topic of the paper. Its README lists every script, what it writes, and where
the result appears in the paper. Scripts read the pipeline outputs (`CHD_DATA_ROOT`, see the main README) and
`analysis_data/` at the repository root, and they write to `analysis_data/<topic>/`. Run every script from the
repository root, e.g. `python analysis/same_window/run_common.py`.

To check a result without rerunning anything, use [`PAPER_MAP.md`](../PAPER_MAP.md) and the archived results
(section A of the main README).

| Paper section | Folder | What it does |
|---|---|---|
| Methods: statistics | [`statistics/`](statistics/) | The tests used throughout and their false-positive rates; ERA5 against gauge precipitation |
| Where compound months increased (Fig. 2) | [`pixel_significance/`](pixel_significance/) | Per-pixel trend tests with a false-discovery rate |
| A broad increase since the late 1970s (Fig. 3) | [`record_shape/`](record_shape/) | Shape of the record and tests for a change of rate |
| The increase is robust to the choice of data | [`alternative_data/`](alternative_data/) | The record with P and PET from other data sets |
| | [`same_window/`](same_window/) | Every record on a common window and common cells |
| | [`era5_free_1deg/`](era5_free_1deg/) | Records with no ERA5 input (Berkeley Earth heat; CRU TS or GPCC drought) |
| | [`pet_choice/`](pet_choice/) | FAO-56 ET0 against ERA5 potential evaporation and CRU TS PET |
| | [`stations/`](stations/) | GHCN-Daily station checks |
| | [`gauge_support/`](gauge_support/) | Station support of the gauge-based precipitation |
| | [`africa/`](africa/) | Africa: gauge-based temperature and precipitation |
| Aridity organizes the increase | [`precip_vs_demand/`](precip_vs_demand/) | Parts of the change carried by precipitation and by evaporative demand |
| | [`et0_drivers/`](et0_drivers/) | Which meteorological drivers changed evaporative demand |
| | [`south_asia/`](south_asia/) | ERA5 humidity against homogenised stations; South Asia |
| ENSO and other modes | [`climate_modes/`](climate_modes/) | Six modes of variability |
| Cropland and human exposure | [`exposure/`](exposure/) | Exposure with HYDE 3.5 population and cropland |
| Supplementary Note 2 | [`sampling/`](sampling/) | Four against 24 hourly values a day, on every land cell |
| Methods: SPEI | [`spei_validation/`](spei_validation/) | The SPEI fit against an independent library |
| The paper's numbers and tables | [`paper_numbers/`](paper_numbers/), [`text_checks/`](text_checks/) | Every reported number, Tables 1–2, the Supplementary Tables |
| Inputs | [`data_download/`](data_download/) | Downloads of the independent data sets |

## Run order (section C of the main README)

1. The pipeline (`run_all.sh`), then the downloads in `data_download/`.
2. Input caches: `alternative_data/prep_era5.py`; `alternative_data/prep_alt.py` for `cru_pre cru_pet gpcc chirps tamsat`;
   `pet_choice/prep_pev.py`; `exposure/prep_hyde.py`; `climate_modes/prep_monthly_compound.py`.
   Then `sampling/follow_land.py` and `sampling/prep_24h.py PET`, which `et0_drivers/` and `south_asia/` read.
3. Experiments: `alternative_data/run_swap.py`; `era5_free_1deg/build_heat.py` then `build_drought.py`;
   `same_window/run_common.py` then `obs1deg_common.py`.
4. Analyses (any order): `pixel_significance/`, `precip_vs_demand/`, `et0_drivers/` (`extract`, `compute`,
   `trends`), `stations/` (`parse_ghcnd.py` first), `africa/`, `gauge_support/`, `south_asia/`, `climate_modes/`,
   `exposure/`, `statistics/`, `record_shape/shape_models.py`.
5. The paper: `paper_numbers/paper_tables.py`, `paper_numbers/land_cells.py`, `text_checks/`, then
   `paper_numbers/make_tex_tables.py`, `make_si_tables.py`, `results_text_numbers.py`, and
   `scripts/14_paper_figures.py`.

## Notes

- A script's header keeps the notes written with it: dates, the reviewer comment or audit item it answered (for
  example R1.5 or "audit item 4"), and references to working notes that are not part of this repository. The
  paper and its Supplementary Information are the authoritative account of the results.
- Scripts marked *supporting* produced checks that informed the revision but are not reported in the paper. They
  are kept for transparency. Some of them, and some auxiliary columns of the archived tables, use statistics the
  paper no longer reports, such as Theil–Sen slopes or pymannkendall's Hamed–Rao test. The paper's numbers use
  only `statistics/robust_stats.py`.
