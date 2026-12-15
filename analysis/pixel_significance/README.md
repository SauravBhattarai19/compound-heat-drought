# Per-pixel trend significance

Run every script from the repository root, e.g. `python analysis/pixel_significance/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `pixel_tests.py` | Per land cell and variable (compound, heatwave, drought), for 1950–2025 and 1979–2025: the Mann–Kendall test with the AR(1) correction, then a 10% false-discovery rate over land. Also the uncorrected test, for comparison | `pixel_significance/pixel_tests_era5.npz`, `land_shares.csv` | Fig. 2 (stippling); land shares in the Results and Methods |
