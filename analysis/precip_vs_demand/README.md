# Separating precipitation and evaporative demand

Run every script from the repository root, e.g. `python analysis/precip_vs_demand/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `detrended_counterfactual.py [cubic | linear]` | SPEI-1 recomputed with the long-term (cubic or linear) change of P, of PET, or of both removed, using the actual distribution fit. Gives the parts of the change in drought and compound months carried by each, for every data set | `counterfactual_v2/detrended_cf_<mode>.csv` | Figs 1, 5; Supplementary Table 11; Methods |
