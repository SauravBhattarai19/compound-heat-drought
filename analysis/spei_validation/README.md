# Check of the SPEI implementation

Run every script from the repository root, e.g. `python analysis/spei_validation/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `spei_vs_lmoments3.py` | Compares the pipeline's vectorized generalized-logistic L-moment fit with the independent `lmoments3` library on 480 random land cell-months (needs `pip install lmoments3` and the L2 store) | printed | Methods (agreement within 3 × 10⁻⁵ SPEI units) |
