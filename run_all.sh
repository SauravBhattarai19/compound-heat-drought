#!/usr/bin/env bash
# Full pipeline for the paper's definition. Safe to re-run: every stage skips completed work.
# Set CHD_ERA5_DIR (input) and CHD_DATA_ROOT (outputs) first; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
LOG="${CHD_DATA_ROOT:-data}/logs"
mkdir -p "$LOG"
run() { echo "=== [$(date)] $1 ==="; shift; python3 "$@" 2>&1 | tee -a "$LOG/$(basename "$1" .py).log"; }
run "Hourly ERA5 (7.7 TB)"      scripts/00_download_era5.py
run "L1 daily fields"           scripts/01_build_daily.py --workers 6
run "L1 one store per month"    scripts/01b_merge_daily.py
run "L2 PET + water balance"    scripts/02_pet_waterbalance.py
run "L3 SPEI"                   scripts/03_paper_definition.py spei
run "L4 T90 + heatwaves"        scripts/03_paper_definition.py heat
run "L5 compound flags"         scripts/03_paper_definition.py compound
run "L6 trends"                 scripts/03_paper_definition.py trends
for step in aridity tables decomp enso cache; do run "Tables + cache: $step" scripts/11_tables_and_cache.py $step; done
echo "=== [$(date)] PIPELINE COMPLETE (next: analysis/README.md, then scripts/14_paper_figures.py) ==="
