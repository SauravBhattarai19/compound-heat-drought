#!/usr/bin/env bash
# Africa recheck inputs (2026-11-03):
#  TAMSAT v3.1 monthly rainfall (Africa, 0.0375 deg, 1983-, gauge-calibrated TIR, built for temporal consistency)
#  NOAA CPC Global Unified daily Tmax (0.5 deg, 1979-, gauge-based)
mkdir -p "$(dirname "$0")/../../analysis_data" && cd "$(dirname "$0")/../../analysis_data"
mkdir -p tamsat_v3.1 cpc_tmax
W="wget -c -q --tries=10 --timeout=120"
B=https://gws-access.jasmin.ac.uk/public/tamsat/rfe/data/v3.1/monthly
for y in $(seq 1983 2025); do for m in 01 02 03 04 05 06 07 08 09 10 11 12; do
  $W -P tamsat_v3.1 $B/$y/$m/rfe${y}_${m}.v3.1.nc || echo "TAMSAT missing $y-$m"; done; done
echo "TAMSAT done $(date)"
for y in $(seq 1979 2025); do $W -P cpc_tmax https://downloads.psl.noaa.gov/Datasets/cpc_global_temp/tmax.$y.nc || echo "CPC missing $y"; done
echo "CPC done $(date)"
