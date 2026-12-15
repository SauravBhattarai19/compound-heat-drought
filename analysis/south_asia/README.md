# Humidity against homogenised stations, and South Asia

Run every script from the repository root, e.g. `python analysis/south_asia/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `hadisdh_humidity.py [--trends-only]` | ERA5 and CRU TS humidity and temperature against HadISDH homogenised station data on identical 5° boxes and months, 1979–2024, by unit. Also South Asia with the station humidity rate | `south_asia/hadisdh_compare_*.csv`, `sas_humidity_scaled_cf.csv` | Supplementary Table 10 |
| `hadisdh_scaled_units.py` | Drought and compound change in every unit, with ERA5's humidity trend scaled to the station rate | `south_asia/hadisdh_scaled_units.csv` | Table 2 (station humidity); Supplementary Table 10; Results (South Asia) |
| `hadisdh_box_robustness.py` | Box-by-box robustness of the comparison | printed | supporting |
| `south_asia.py, sas_et0_drivers.py, sas_cru_vap.py` | Earlier South Asia checks: other data sets, drivers of ET0, CRU TS vapour pressure | `south_asia/*.csv` | supporting |
