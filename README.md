# compound-heat-drought

Code for the paper

> Bhattarai, S., Pradhan, N. R. and Talchabhadel, R. **Compound heatwave and drought months nearly doubled on land
> and rose most steeply in drylands.** Submitted to *npj Natural Hazards*.

| | |
|---|---|
| **Code**: this repository, release **v1.2.0** | Zenodo, doi:[10.5281/zenodo.25870433](https://doi.org/10.5281/zenodo.25870433) |
| **Data**: derived fields and every result table | Zenodo, doi:[10.5281/zenodo.25870432](https://doi.org/10.5281/zenodo.25870432) |

**Release v1.2.0 uses all 24 hourly ERA5 values of each day.** Evapotranspiration is computed at the monthly step of
FAO-56, with the soil heat flux. Releases v1.0.0 to [v1.1.2](https://github.com/SauravBhattarai19/compound-heat-drought/tree/v1.1.2)
used four ERA5 fields a day (00, 06, 12 and 18 UTC) and a daily evapotranspiration step. The definitions, the
statistics and the independent data sets are the same. Over land the change in compound months is 0.93 per year here and 0.90 in
v1.1.2; Supplementary Note 2 and `analysis/sampling/` compare the two. Cite the release whose numbers you use.

The code builds monthly heatwave, drought and compound heatwave–drought flags on the global 0.25° ERA5 grid for
1950–2025. It also contains the analyses that test the record against independent data, separate the roles of
precipitation and evaporative demand, and estimate exposure. Every figure, table and number in the paper is made
by a script in this repository.

**To find where a result comes from, start with [`PAPER_MAP.md`](PAPER_MAP.md).** It links every figure, table
and supplementary item to the script that makes it and the archived data file it reads.

## Definition used in the paper

| | |
|---|---|
| Heatwave month | ≥1 day inside a run of ≥3 consecutive days with daily T<sub>max</sub> > T90(day of year). T90 is the 90th percentile of 1961–1990 T<sub>max</sub> in a ±15-day window. |
| Drought month | SPEI-1 ≤ −1. The water balance is D = P − PET, with PET from FAO-56 Penman–Monteith (monthly step, soil heat flux included). A generalized-logistic distribution is fitted by L-moments per calendar month over 1950–2025. |
| Compound month | A heatwave month that is also a drought month. |
| Input | ERA5, all 24 hourly values of each day, 1950–2025 |
| Domain | Land excluding Antarctica (`analysis_land` in the data deposit). |

`config.py` holds the periods and constants. The paper uses only the combination above.

## Statistics

| What | How | Code |
|---|---|---|
| Change (primary measure) | Mean of 1996–2025 minus mean of 1950–1979. The 95% CI and p come from Student's t with degrees of freedom reduced for lag-1 autocorrelation | `analysis/statistics/robust_stats.py` (`period_diff`) |
| Trend | Ordinary least squares over 1979–2025, reported per decade. The standard error and degrees of freedom are adjusted for lag-1 autocorrelation of the residuals | `robust_stats.py` (`ols_trend`) |
| Per-pixel significance | Tie-corrected Mann–Kendall test with an autocorrelation correction (Hamed–Rao factor for a fitted AR(1) process). The false-discovery rate is 10% over land (Benjamini–Hochberg) | `analysis/pixel_significance/pixel_tests.py` |
| Test sizes | Monte-Carlo false-positive rates of all three tests under AR(1) noise | `analysis/statistics/size_check*.py` |

## Repository layout

```
PAPER_MAP.md              every figure, table and supplementary item -> script -> data file
config.py                 paths, periods and method constants for the pipeline (single source of truth)
src/chd/                  library
  daily24                   L1  hourly ERA5 -> daily fields
  pet                       L2  FAO-56 reference evapotranspiration (monthly step, soil heat flux)
  spei                      L3  SPEI-1/3/6/12
  thresholds, heatwave      L4  T90(day of year) and heatwave metrics
  compound                  L5  monthly compound flags
  trends                    L6  per-pixel trend statistics
  drylands, regions, enso,  aridity index and classes, Koppen deserts, IPCC AR6 regions, ENSO (RONI),
  leading, agriculture,     heat- vs drought-leading onset order, cropland and population layers
  population
  manuscript_figures        result tables and ancillary layers
  nature_figures            figure style, figure cache, Supplementary Figs 2 and 8
  revision_figures          the paper's figures
scripts/
  00_download_era5.py       hourly ERA5 from the NSF NCAR copy (no login)
  01, 01b                   L1 daily fields; one store per month
  02_pet_waterbalance.py    L2 monthly P, PET and P - PET
  03_paper_definition.py    L3-L6 (spei, heat, compound, trends)
  11_tables_and_cache.py    result tables, ancillary layers and the figure cache
  13_export_zenodo.py       writes the data deposit
  14_paper_figures.py       draws every figure of the paper
analysis/                 every analysis beyond the pipeline, one folder per topic (index: analysis/README.md)
tests/                    plain-assert unit tests: python tests/test_*.py
```

Each pipeline stage reads the previous stage's Zarr store and writes its own. A stage skips outputs that already
exist, so every script can be re-run safely.

## Install

```bash
conda create -n chd python=3.12 && conda activate chd
pip install -r requirements.txt
python tests/test_pet.py && python tests/test_spei.py && python tests/test_l4_kernels.py && python tests/test_leading.py
```

## Reproduce

### A. Every figure and table of the paper from the archived data (minutes, laptop)

Download `paper_results.zip` and `hyde35_population_cropland_1950_2025.nc` from the data deposit. Then run, from
the repository root:

```bash
unzip paper_results.zip                     # creates analysis_data/ and figures/manuscript/
cp hyde35_population_cropland_1950_2025.nc analysis_data/exposure/
python scripts/14_paper_figures.py                       # Figs 1-7, Supplementary Figs 1-8 -> figures/paper_R1/
python analysis/paper_numbers/make_tex_tables.py         # Tables 1-2        -> analysis_data/paper_numbers/
python analysis/paper_numbers/make_si_tables.py          # Supplementary Tables -> analysis_data/paper_numbers/si_tables/
python analysis/paper_numbers/results_text_numbers.py    # every number quoted in the Results
```

These commands reproduce the paper's figures pixel for pixel and its tables exactly.
`analysis_data/MANIFEST.csv` (in the zip) lists each file with the script that wrote it and the paper items it
supports.

### B. The ERA5 record from scratch (days; a large-memory machine)

1. **ERA5 input.** `scripts/00_download_era5.py` fetches the hourly fields from the public NSF NCAR copy
   ([d633000](https://rda.ucar.edu/datasets/d633000/), `s3://nsf-ncar-era5`) into `$CHD_ERA5_DIR`: 2 m temperature and
   dewpoint, 10 m wind, surface pressure, convective and large-scale precipitation, and downward shortwave and
   longwave radiation. That is 7.7 TB. The download can be resumed, and it stops when less than 1 TB is free.
2. **Output location.** `export CHD_DATA_ROOT=/path/with/~600GB/free`. The L1 daily stores alone take about 554 GB.
   The daily T<sub>max</sub> cache (`.tasmax_cache/`, 108 GB) is written next to `config.py`; put it on a fast disk.
3. **Ancillary inputs.** These go in `data_aux/` next to `config.py`. The Köppen–Geiger map (Beck et al. 2018),
   MIRCA2000 and RONI download automatically on first use. LandScan Global 2024 needs a free ORNL account:
   download it from https://landscan.ornl.gov/ into `data_aux/population/` (see `src/chd/population.py`).
4. Run:

```bash
./run_all.sh            # download, L1 -> L6, tables, figure cache; logs go to $CHD_DATA_ROOT/logs
```

The pipeline is I/O-bound, and the worker counts are tuned for spinning disks. L1 reads the whole hourly archive, and
L4 holds the full-record daily T<sub>max</sub> in memory (~110 GB).

### C. The robustness, attribution and exposure analyses (hours to days)

These scripts read the pipeline outputs from B plus independent data sets: CRU TS, GPCC, CHIRPS, TAMSAT, Berkeley
Earth, GHCN-Daily, NOAA CPC, HadISDH, ERA5 monthly means, HYDE 3.5, ISIMIP3a and the climate-mode indices.
`analysis/data_download/` fetches them into `analysis_data/`. [`analysis/README.md`](analysis/README.md) gives the
run order, and each folder has its own README.

## Known limitations

- Single compound months depend on the input sampling more than the long-term change does: 19% of the compound months
  of this release are not compound in the four-hour record of v1.1.2 (Supplementary Note 2).
- To rebuild the comparison in `analysis/sampling/`, the four-hour record must come from release v1.1.2. Its results
  are archived in `paper_results.zip`.
- Ocean cells are computed but have no meaning. Every statistic uses the analysis land mask.
- The size of the change depends on the input data. The paper reports the range across all records
  (Supplementary Table 7). Humid Central and East Africa is the least certain region.

## Citation and licence

Please cite the paper and the archived code (`CITATION.cff`). Code: MIT (`LICENSE`). The ERA5-derived data contain
modified Copernicus Climate Change Service information.
