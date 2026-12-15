# Statistical tests

Run every script from the repository root, e.g. `python analysis/statistics/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `robust_stats.py` | The tests behind every aggregate number of the paper. `period_diff`: change between two period means, with an effective-sample-size t interval. `ols_trend`: OLS slope with an AR(1)-adjusted t. `p_trend`: Mann–Kendall test with a Hamed–Rao factor for a fitted AR(1) process (per pixel). `fdr_bh`: Benjamini–Hochberg. Imported by most other folders | — | Methods; every change, trend and p-value |
| `size_check_ols.py` | Monte-Carlo false-positive rates of the trend and period-change tests under AR(1) noise | `audit/size_check_ols.csv` | Methods |
| `size_check_period_diff.py` | The same for the period-change test, for each period design of the paper | `audit/size_check_period_diff.csv` | Methods |
| `size_check.py` | False-positive rates of Mann–Kendall variants; selects `p_trend` | `audit/size_check.csv` | Methods |
| `unit_series_persistence.py` | Lag-1 autocorrelation of every unit's series | `audit/unit_series_persistence.csv` | Methods |
| `era5_precip_drift.py` | ERA5 minus CRU TS / GPCC precipitation over land and AR6 regions, with step and period tests | `audit/era5_minus_gauge_*.csv` | Supplementary Fig. 3 |
| `hr_diagnostics.py, robust_pvalues.py` | Diagnostics of pymannkendall's Hamed–Rao test, and earlier p-values recomputed with `p_trend` | `audit/` | supporting |
| `amo_edge_check.py` | Edge effects of the running mean in the mode correlations | `audit/amo_edge_check.csv` | supporting |
| `ts_vs_ols_efficiency.py` | Efficiency of Theil–Sen against OLS at these series lengths | printed | supporting |
