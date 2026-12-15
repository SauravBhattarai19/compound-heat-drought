# ENSO and other modes of variability

Run every script from the repository root, e.g. `python analysis/climate_modes/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `prep_monthly_compound.py` | The monthly compound flags on the land cells | `cache/compound_monthly_land.npz` | input |
| `modes.py` | ENSO, IOD, NAO, SAM, PDO and AMO. Series and indices are anomalies from a centred 21-year running mean. Gives correlations with effective sample sizes, per-pixel maps at a 10% false-discovery rate, a joint regression, the part of the trend carried by the modes, and lagged correlations | `modes/*.csv` | Supplementary Table 11; Results |
