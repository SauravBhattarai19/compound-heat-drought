#!/usr/bin/env bash
# Independent precipitation/PET data and climate-mode indices (public, no login), into analysis_data/.
mkdir -p "$(dirname "$0")/../../analysis_data" && cd "$(dirname "$0")/../../analysis_data"
W="wget -c -q --tries=10 --timeout=120"
# 1. CRU TS 4.10 (1901-2025, 0.5 deg): precipitation, FAO-56 PM PET, Tmax, Tmean (netCDF incl. 'stn' station counts)
CRU=https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/cruts.2604091129.v4.10
for v in pre pet tmx tmp; do $W -P cru_ts4.10 $CRU/$v/cru_ts4.10.1901.2025.$v.dat.nc.gz && echo "CRU $v ok"; done
$W -P cru_ts4.10 https://crudata.uea.ac.uk/cru/data/hrg/cru_ts_4.10/Release_Notes_CRU_TS_4.10.txt
echo "DONE $(date)"
# added 2026-11-03 for the South Asia ET0-driver check: vapour pressure and cloud cover
for v in vap cld; do $W -P cru_ts4.10 $CRU/$v/cru_ts4.10.1901.2025.$v.dat.nc.gz && echo "CRU $v ok"; done
