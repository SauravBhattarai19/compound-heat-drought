# Every record on one common window

Run every script from the repository root, e.g. `python analysis/same_window/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `run_common.py [--from-cache W ...]` | Every 0.25° record (ERA5, CRU-P, CRU-full, GPCC-P, ERA5-pev; plus CHIRPS-P and TAMSAT-P on W2) on common cells and windows: W1 = 1951–2020, W2 = 1983–2020 (60°S–60°N). Writes the change, trends, P-only and PET-only counterfactuals, and tests for a change of rate. `--from-cache` rebuilds the tables from `cells_<W>.npz` | `same_window/table_*.csv`, `accel_*.csv`, `cells_*.npz` | Supplementary Tables 6–8; input to `paper_numbers/paper_tables.py` |
| `obs1deg_common.py` | The 1° records of `era5_free_1deg/` on W1, including the two with no ERA5 input | `same_window/obs1deg_W1_*.csv` | Supplementary Tables 6–7 |
