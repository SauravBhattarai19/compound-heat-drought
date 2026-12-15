# Records with no ERA5 input, on the 1° Berkeley Earth grid

Run every script from the repository root, e.g. `python analysis/era5_free_1deg/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `common.py` | Shared helpers: heatwave months with missing days, and area-conservative 1° aggregation. Also used by `stations/` and `africa/` | — | — |
| `test_heat_code.py` | TEST: `common.heat_months` reproduces the pipeline's heatwave months exactly | printed | — |
| `test_heat_nan_path.py` | TEST: the missing-day path against an independent reference implementation | printed | — |
| `build_heat.py` | Daily T<sub>max</sub> on the 1° grid for Berkeley Earth and ERA5, then heatwave months | `obs1deg/heat.npz`, `tx_*.npy` | input to `same_window/obs1deg_common.py` and `africa/` |
| `build_drought.py` | 1° SPEI-1 drought months from ERA5, CRU TS, and GPCC with CRU TS PET | `obs1deg/drought.npz` | input |
| `analyse.py` | The earlier heat × drought comparison on each record's own period | `obs1deg/*.csv` | supporting (replaced by `same_window/obs1deg_common.py`) |
| `berkeley_coverage.py` | Berkeley Earth coverage checks behind the choice of window (1951–2023) | printed | supporting |
