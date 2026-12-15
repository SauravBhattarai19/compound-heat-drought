#!/usr/bin/env bash
# Downloads run by hand, recorded for reproducibility. Everything lands in analysis_data/.
mkdir -p "$(dirname "$0")/../../analysis_data" && cd "$(dirname "$0")/../../analysis_data"
# GHCN-Daily (NOAA NCEI): inventory, station list, readme, full archive (3.8 GB)
mkdir -p ghcnd && cd ghcnd
wget -c https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-inventory.txt \
        https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd-stations.txt \
        https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt \
        https://www.ncei.noaa.gov/pub/data/ghcn/daily/ghcnd_all.tar.gz
# station files actually used are extracted by stations (selected_files.txt):
#   tar -xzf ghcnd_all.tar.gz -C dly -T selected_files.txt
cd ..
# ISIMIP3a histsoc population (HYDE-based) and LUH2 land use -- cross-check for HYDE 3.5
mkdir -p isimip3a_histsoc && cd isimip3a_histsoc
B=https://files.isimip.org/ISIMIP3a/InputData/socioeconomic
for f in pop/histsoc/population_histsoc_15arcmin_annual_1901_2021.nc pop/histsoc/population_histsoc_15arcmin_annual_1901_2021.json \
         pop/histsoc/population_histsoc_national_annual_1850_2021.csv landuse/histsoc/landuse-totals_histsoc_annual_1901_2021.nc \
         landuse/histsoc/landuse-totals_histsoc_annual_1901_2021.json; do wget -c $B/$f; done
cd ..
# MANUAL (browser; the Yoda server has an anti-bot challenge):
#   HYDE 3.5 baseline, https://geo.public.data.uu.nl/vault-hyde/hyde35_c9_apr2025%5B1749214444%5D/original/gbc2025_7apr_base/NetCDF/
#   files: population.nc urban_population.nc rural_population.nc cropland.nc total_irrigated.nc total_rainfed.nc -> analysis_data/hyde_3.5/
