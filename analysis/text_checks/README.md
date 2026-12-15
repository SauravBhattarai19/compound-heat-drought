# Numbers for specific statements

Run every script from the repository root, e.g. `python analysis/text_checks/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `text_checks.py` | Each desert patch against its host region; aridity classes under alternative dryland classifications; shares of cropland and population in cells with a significant increase | `text_checks/desert_vs_host.csv`, `aridity_robust.csv`, `cropland_pop_sig.csv` | Figs 6–7; Supplementary Tables 3, 5 |
| `sampling_change.py` | The 6-hourly against hourly sampling test, on the paper's measures of change | `text_checks/sampling_change_cells.csv`, `sampling_change_classes.csv` | Supplementary Note 2, Fig. 1, Table 4 |
| `enso_period_change.py` | Land-mean change and 1979–2025 trend with each ENSO phase's mean anomaly removed | `text_checks/enso_period_change.csv` | Results (ENSO) |
