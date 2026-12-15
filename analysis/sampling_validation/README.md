# 6-hourly against hourly ERA5 (Supplementary Note 2)

The pipeline builds daily fields from 4 synoptic hours. These scripts rerun the whole chain at 120 land cells (24
per aridity class) with all 24 hourly values from the CDS: daily fields, FAO-56 PET, SPEI-1, T90 heatwaves and
compound months. The results are then compared.

| Script / file | What it does |
|---|---|
| `select_points.py` | Chooses the 120 cells → `points.csv` |
| `download.py` | Downloads hourly ERA5 point series from the CDS (`cdsapi`) → `pts/` |
| `analyze_point.py`, `run_all.py` | Rerun the chain at each cell with 4 and with 24 hours → `validation_points.csv`, `validation_annual.npz` |
| `summarize.py`, `summarize_agg.py`, `make_fig.py`, `validation_by_class.csv`, `validation_agg.csv` | The summaries and figure of the submitted version |

The revised paper summarises the same runs with its own measures of change, in
`analysis/text_checks/sampling_change.py` (Supplementary Table 4). Supplementary Fig. 1 is drawn by
`scripts/14_paper_figures.py S_sampling` from `validation_annual.npz` and `points.csv`.
