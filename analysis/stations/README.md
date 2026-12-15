# GHCN-Daily station checks

Run every script from the repository root, e.g. `python analysis/stations/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `parse_ghcnd.py` | Selected GHCN-Daily `.dly` files into daily arrays. Values with a quality flag are dropped | `ghcnd/ghcnd_daily_1951_2023.npz` | input |
| `station_heat.py` | Heatwave months at each station against ERA5 and Berkeley Earth at its cell. Each station's missing days are imposed on the gridded series | `stations/heat_stations.csv` | Supplementary Table 8; Methods (2,915 stations) |
| `station_precip.py` | Station precipitation trends; drought and compound months from station precipitation against ERA5 | `stations/precip_stations.csv` | supporting (Table 4) |
| `summaries.py` | Station results by network (US cooperative, US first-order, outside the US), country and region | printed | Supplementary Information (station agreement by network) |
