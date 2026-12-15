#!/usr/bin/env bash
# Berkeley Earth gridded daily TMAX (1 deg, station-based, independent of ERA5), 1950-2025
mkdir -p "$(dirname "$0")/../../analysis_data" && cd "$(dirname "$0")/../../analysis_data"
B=https://berkeley-earth-temperature.s3.us-west-1.amazonaws.com/Global/Gridded
for d in 1950 1960 1970 1980 1990 2000 2010 2020; do
  wget -c -q --tries=10 --timeout=120 -P berkeley_tmax $B/Complete_TMAX_Daily_LatLong1_$d.nc && echo "BE $d ok"; done
echo "DONE $(date)"
