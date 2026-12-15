# Africa

Run every script from the repository root, e.g. `python analysis/africa/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `cpc_heat_check.py` | Heatwave months over Africa from ERA5, Berkeley Earth and the gauge-based NOAA CPC analysis on common 1° cells, 1979–2023, each with a 1981–2010 baseline | `africa/cpc_heat_check.csv`, `cpc_heat_series.csv`, `cpc_coverage.csv` | Supplementary Table 8 |
| `africa_tamsat.py` | Every precipitation source on the TAMSAT cells (run after the TAMSAT experiments of `run_swap.py`) | `swap/africa_tamsat_compare.csv` | supporting (Supplementary Table 8a uses `same_window/`) |
