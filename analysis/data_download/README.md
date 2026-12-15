# Downloading the independent data sets

These scripts fetch the data sets that test the ERA5 record, into `analysis_data/` at the repository root. All are
public. Most need no login; `dl_era5_pev.py` needs a Copernicus CDS account (`~/.cdsapirc`).

| Script | Downloads | Into `analysis_data/` |
|---|---|---|
| `dl_cru.sh` | CRU TS 4.10 (0.5°, 1901–2025): precipitation, FAO-56 PET, T<sub>max</sub>, T<sub>mean</sub>, vapour pressure, cloud cover, with station counts | `cru_ts4.10/` |
| `dl_gpcc.sh` | GPCC Full Data Monthly v2022 (0.25°, 1891–2020, with gauge counts) | `gpcc_v2022/` |
| `dl_indices_chirps.sh` | Climate-mode indices (IOD/DMI, NAO, SAM, PDO, AMO); CHIRPS v3 monthly (0.05°, 1981–, 60°S–60°N) | `indices/`, `chirps_v3/` |
| `dl_berkeley.sh` | Berkeley Earth gridded daily T<sub>max</sub> (1°) | `berkeley_tmax/` |
| `dl_tamsat_cpc.sh` | TAMSAT v3.1 monthly rainfall (Africa); NOAA CPC Global Unified daily T<sub>max</sub> (0.5°, 1979–) | `tamsat_v3.1/`, `cpc_tmax/` |
| `dl_era5_pev.py` | ERA5 monthly-mean potential evaporation and evaporation, 1950–2025 (CDS API) | `era5_pev/` |
| `dl_manual_and_misc.sh` | GHCN-Daily (full archive); ISIMIP3a population and land use | `ghcnd/`, `isimip3a_histsoc/` |

Two data sets must be downloaded by hand:

- **HYDE 3.5** (baseline scenario `gbc2025_7apr_base`, NetCDF). The URL and file names are in
  `dl_manual_and_misc.sh`. The server blocks automated downloads. Put the files in `analysis_data/hyde_3.5/`.
- **HadISDH.land 4.6.1.2024f** (https://www.metoffice.gov.uk/hadobs/hadisdh/): the 5° gridded anomaly files
  (`*_FLATgridHOM5by5_anoms9120.nc`) for vapour pressure, specific humidity and temperature, and the station
  lists. Put them in `analysis_data/hadisdh_4.6.1/`.

The ENSO index (RONI), the Köppen–Geiger map and LandScan are inputs of the main pipeline (see the main README).
