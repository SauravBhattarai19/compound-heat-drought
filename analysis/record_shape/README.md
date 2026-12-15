# Shape of the record and tests for a change of rate

Run every script from the repository root, e.g. `python analysis/record_shape/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `shape_models.py` | Six shapes of each land-mean record (line, quadratic, cubic, hinge, step, step plus trend), each with AR(1) errors and compared by BIC. Also a sup-F test for a change of slope, and trends before and after 1979, for every record | `7_shape_models.csv` (in this folder) | Supplementary Table 6 |
| `trend_acceleration_tests.py` | Earlier tests of acceleration (Newey–West), OLS against Theil–Sen, and Pettitt change points on the ERA5 land series; its helpers are imported by the next two scripts | CSVs in this folder | supporting |
| `changepoint_trend_onset.py` | Trend-onset change points by region. No `__main__` guard: run it, never import it | CSVs in this folder | supporting |
| `battery_across_datasets.py` | The earlier test battery applied to every alternative record | CSVs in this folder | supporting |

The submitted version reported an acceleration and Pettitt change points. The revised paper replaced them with the
tests of Supplementary Table 6. The supporting scripts are the earlier tests, kept for transparency.
