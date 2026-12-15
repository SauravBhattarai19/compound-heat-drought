#!/usr/bin/env bash
# Independent precipitation/PET data and climate-mode indices (public, no login), into analysis_data/.
mkdir -p "$(dirname "$0")/../../analysis_data" && cd "$(dirname "$0")/../../analysis_data"
W="wget -c -q --tries=10 --timeout=120"
# 2. GPCC Full Data Monthly v2022 (0.25 deg, 1941-2020; includes gauge counts)
G=https://opendata.dwd.de/climate_environment/GPCC/full_data_monthly_v2022/025
for dec in 1941_1950 1951_1960 1961_1970 1971_1980 1981_1990 1991_2000 2001_2010 2011_2020; do
  $W -P gpcc_v2022 $G/full_data_monthly_v2022_${dec}_025.nc.gz && echo "GPCC $dec ok"; done
echo "DONE $(date)"
