#!/usr/bin/env bash
# Independent precipitation/PET data and climate-mode indices (public, no login), into analysis_data/.
mkdir -p "$(dirname "$0")/../../analysis_data" && cd "$(dirname "$0")/../../analysis_data"
W="wget -c -q --tries=10 --timeout=120"
# 3. Climate-mode indices (monthly)
mkdir -p indices
$W -O indices/dmi_hadisst.txt https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data
$W -O indices/nao_cpc.txt https://www.cpc.ncep.noaa.gov/products/precip/CWlink/pna/norm.nao.monthly.b5001.current.ascii
$W -O indices/aao_sam_cpc.txt https://www.cpc.ncep.noaa.gov/products/precip/CWlink/daily_ao_index/aao/monthly.aao.index.b79.current.ascii
$W -O indices/pdo_ersst.txt https://www.ncei.noaa.gov/pub/data/cmb/ersst/v5/index/ersst.v5.pdo.dat
$W -O indices/amo_psl.txt https://psl.noaa.gov/data/correlation/amon.us.long.data
echo "indices done"
# 4. CHIRPS v3 monthly (0.05 deg, 1981-, 60S-60N), single netCDF (~8.3 GiB)
$W -P chirps_v3 https://data.chc.ucsb.edu/products/CHIRPS/v3.0/monthly/global/netcdf/chirps-v3.0.monthly.nc && echo "CHIRPS ok"
echo "DONE $(date)"
