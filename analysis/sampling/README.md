# Four against 24 hourly values a day (Supplementary Note 2)

The paper's record uses all 24 hourly ERA5 values of each day and a monthly FAO-56 step with soil heat flux. Releases
up to v1.1.2 used four fields a day (00, 06, 12 and 18 UTC) and a daily step. These scripts build both, and the
version in between, on every analysis-land cell. Each version has its own T90 and its own SPEI-1 fit.

Run every script from the repository root, e.g. `python analysis/sampling/<script>`, in this order.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `follow_land.py` | Copies the land cells of the daily fields (L1) to one file per variable and month | `h24/land_daily/` (205 GB, can be rebuilt) | input, also for `et0_drivers/` and `south_asia/` |
| `prep_24h.py {heat, P, PET}` | Heatwave months, monthly P, and ET0 with the daily and the monthly step | `h24/{heat,P,PET}.npz` | input |
| `compare_24h.py [experiment ...]`, then `compare_24h.py table` | Drought and compound months for each combination of inputs | `h24/exp_*.npz`, `h24/units.csv`, `h24/agreement.csv` | input |
| `sampling_full_grid.py` | The three versions compared: changes by class and region, agreement by month, differences in the inputs | `text_checks/sampling_full_{units,agreement,series}.csv`, `sampling_full_inputs.txt` | Supplementary Note 2, Fig. 1, Table 4 |
| `common.py` | Shared paths and functions | | |

**The four-hour record** comes from release v1.1.2. Run its pipeline and its `analysis/alternative_data/prep_era5.py`, then
copy its `era5_land.npz` to `analysis_data/cache/era5_land_4h.npz` and its `.tasmax_cache/` to `.tasmax_cache_4h/` here.
Without it, `sampling_full_grid.py` and the experiments that use four-hour inputs (`submitted`, `heat24`, `P24`,
`heat24_P24`) cannot run. The results are archived in `paper_results.zip`.
