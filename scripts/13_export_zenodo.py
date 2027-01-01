#!/usr/bin/env python3
"""Export the derived data behind the paper to a Zenodo-ready folder (data deposit v1.2.0: all 24 hourly ERA5 values a day).

Only the paper's single definition is exported: heatwave baseline 1961-1990, SPEI-1, SPEI calibration
1950-2025 (full record).

    python scripts/13_export_zenodo.py OUTDIR [step ...]
    steps (default: all): flags masks maps hyde landscan results cells

Writes, under OUTDIR (a step skips any output that already exists; delete it to rebuild):
  monthly_flags_1950_2025.nc               monthly heat / drought / compound flags (int8, 0.25 deg)
  masks_era5_grid.nc                       analysis land, aridity index + class, Koppen B/BW, desert patches
  change_and_significance_1950_2025.nc     per-pixel period means and change, and the per-pixel trend tests
                                           (autocorrelation-corrected Mann-Kendall, false-discovery rate)
  hyde35_population_cropland_1950_2025.nc  HYDE 3.5 annual population and cropland on the ERA5 grid
  landscan_population_2024.nc              LandScan Global 2024 population on the ERA5 grid (fixed-population check)
  paper_results/                           every table behind the paper's numbers, figures and tables, laid out
                                           as the code expects (zip it; users unzip it in the repository root),
                                           with analysis_data/MANIFEST.csv: file, producing script, paper items
  alternative_data_cells/                  per-cell annual counts for every alternative data set (common windows)
"""
import csv
import shutil
import sys
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
import config as C  # noqa: E402
from chd import drylands, manuscript_figures as mf  # noqa: E402

BASE = C.HW_BASELINES["1961_1990"]
CALIB = C.SPEI_CALIB_PERIODS["1950_2025"]
TS = C.SPEI_COMPOUND_TS
DR = ROOT / "analysis_data"            # outputs of the analysis/ scripts
FIGM = C.FIG_DIR / "manuscript"        # figure cache and tables (scripts/11)
ARCHIVE_DR = "analysis_data"           # the same folder inside paper_results.zip (path the public code reads)

GLOBAL_ATTRS = dict(
    definition=("heatwave month: >=1 day inside a run of >=3 consecutive days with daily "
                "Tmax > day-of-year T90 (1961-1990 baseline, +/-15-day window); drought "
                "month: SPEI-1 <= -1.0 (log-logistic, calibrated 1950-2025); compound "
                "month: both in the same calendar month"),
    hw_baseline="1961_1990", spei_timescale=TS, spei_calibration="1950_2025",
    source="Derived from ERA5 (Hersbach et al. 2020), Copernicus Climate Change Service",
    inputs=("daily fields from all 24 hourly ERA5 values (NSF NCAR copy, d633000); FAO-56 reference "
            "evapotranspiration at the monthly step with soil heat flux"),
    version="1.2.0 (versions 1.0.0 and 1.1.0 used four ERA5 fields a day and a daily evapotranspiration step)",
    grid="ERA5 0.25 deg regular lat-lon, latitude 90 to -90, longitude -180 to 179.75",
    note="Ocean cells are computed but not meaningful; use analysis_land from masks_era5_grid.nc",
)

FLAG_META = {
    "heat": "month contains >=1 heatwave day",
    "drought": "SPEI-1 <= -1.0",
    "compound": "heat AND drought",
    "heat_only": "heat AND NOT drought",
    "drought_only": "drought AND NOT heat",
}

ZLIB = dict(zlib=True, complevel=4)

# --------------------------------------------------------------------------------------------------------------- #
# paper_results.zip: (path, producing script, paper items, description)
#   "DR:<p>"  = analysis_data/<p> here, analysis_data/<p> in the archive
#   "FIG:<p>" = figures/manuscript/<p> (same path in the archive)
# --------------------------------------------------------------------------------------------------------------- #
PN, SW, ST = "analysis/paper_numbers", "analysis/same_window", "analysis/statistics"
RESULTS = [
    # ---- the paper's numbers, by unit
    ("DR:paper_numbers/S1_units_era5.csv", f"{PN}/paper_tables.py",
     "Tables 1-2; Figs 3-6; Supplementary Tables 1, 3; Results text",
     "ERA5 compound, heatwave and drought months for every unit (land, aridity classes, drylands, 44 AR6 regions, "
     "15 desert patches, person- and cropland-weighted land): 1950-2025 mean; 1950-1979 (early) and 1996-2025 "
     "(late) means; change late-early with 95% CI and p (period test, effective sample size); OLS trend "
     "1979-2025 per decade with 95% CI and p (AR(1)-adjusted t); OLS trend 1950-1978 (trpre, p_pre)"),
    ("DR:paper_numbers/S2_units_across_W1.csv", f"{PN}/paper_tables.py",
     "Tables 1-2 (range across data sets); Supplementary Tables 1, 3, 15",
     "Every unit with each of five records (ERA5, CRU-P, CRU-full, GPCC-P, ERA5-pev) on the common window "
     "1951-2020 and common cells: early/late means, change, p, OLS trend 1979-2020"),
    ("DR:paper_numbers/S2_units_across_W1_summary.csv", f"{PN}/paper_tables.py",
     "Tables 1-2; Fig. 6; Results text", "Agreement across the five records of S2: number of data sets with a "
     "significant increase, range of the relative change and of the trend"),
    ("DR:paper_numbers/S3_units_across_W2.csv", f"{PN}/paper_tables.py", "supporting (Methods, 1983-2020 window)",
     "As S2 on 1983-2020 and 60S-60N, adding CHIRPS-P (and TAMSAT-P over Africa)"),
    ("DR:paper_numbers/S3_units_across_W2_summary.csv", f"{PN}/paper_tables.py", "supporting (Methods, 1983-2020 window)",
     "Agreement summary of S3"),
    ("DR:paper_numbers/results_text_numbers.txt", f"{PN}/results_text_numbers.py", "Results text",
     "Every number quoted in the Results, printed from the tables in this archive"),
    ("DR:paper_numbers/table1_regional.tex", f"{PN}/make_tex_tables.py", "Table 1", "LaTeX body of Table 1"),
    ("DR:paper_numbers/table2_aridity.tex", f"{PN}/make_tex_tables.py", "Table 2", "LaTeX body of Table 2"),
    ("DR:paper_numbers/land_cells_1950_2025.npz", f"{PN}/land_cells.py", "Figs 1, 3-7; Supplementary Figs 4-6",
     "Per analysis-land cell: flattened ERA5 grid index (cell), lat, lon, aridity index (ai), AR6 region index "
     "(ar6), and annual heatwave months 1950-2025 (heat, 76 x N)"),
    # ---- maps and per-pixel tests
    ("DR:swap/era5_1950_2025_cells.npz", "analysis/alternative_data/run_swap.py", "Figs 1, 3-7; all ERA5 unit numbers",
     "Per analysis-land cell: annual compound and drought months 1950-2025 (76 x N), ERA5, the paper's definition"),
    ("DR:pixel_significance/pixel_tests_era5.npz", "analysis/pixel_significance/pixel_tests.py",
     "Fig. 2 (stippling); Results text",
     "Per cell and variable, windows 1950-2025 and 1979-2025: autocorrelation-corrected Mann-Kendall z and p, "
     "significance at a 10% false-discovery rate over land (sigfdr), and uncorrected p < 0.05 (signaive)"),
    ("DR:pixel_significance/land_shares.csv", "analysis/pixel_significance/pixel_tests.py", "Fig. 2; Results text",
     "Land-area shares with a significant increase or decrease under each test, and with a positive change"),
    # ---- robustness to the choice of data
    ("DR:same_window/table_W1_1951_2020.csv", f"{SW}/run_common.py", "Supplementary Table 7",
     "Every 0.25-deg record (ERA5, CRU-P, CRU-full, GPCC-P, ERA5-pev) on 1951-2020 and common cells, by group: "
     "change with CI and p, trends; actual and P-only / PET-only counterfactuals"),
    ("DR:same_window/table_W2_1983_2020.csv", f"{SW}/run_common.py", "Supplementary Table 7",
     "As W1 on 1983-2020 (60S-60N), adding CHIRPS-P and TAMSAT-P"),
    ("DR:same_window/obs1deg_W1_table.csv", f"{SW}/obs1deg_common.py", "Supplementary Table 7; Results text",
     "1-deg records on 1951-2020: heat {ERA5, Berkeley Earth} x drought {ERA5, CRU, GPCC with CRU PET}; the "
     "Berkeley x CRU and Berkeley x GPCC records contain no ERA5 input"),
    ("DR:same_window/obs1deg_W1_series.csv", f"{SW}/obs1deg_common.py", "supporting (series behind Supplementary Table 7)",
     "Annual land-mean series of the 1-deg records"),
    ("DR:same_window/accel_W1_1951_2020.csv", f"{SW}/run_common.py", "Supplementary Table 6",
     "Tests for a change of rate, 0.25-deg records, 1951-2020"),
    ("DR:same_window/accel_W2_1983_2020.csv", f"{SW}/run_common.py", "Supplementary Table 6",
     "Tests for a change of rate, 1983-2020"),
    ("DR:same_window/obs1deg_W1_accel.csv", f"{SW}/obs1deg_common.py", "Supplementary Table 6",
     "Tests for a change of rate, 1-deg records"),
    ("DR:audit/era5_minus_gauge_annual.csv", f"{ST}/era5_precip_drift.py", "Supplementary Fig. 3",
     "Annual ERA5 minus CRU TS / GPCC precipitation (% of the gauge mean), land and AR6 regions"),
    ("DR:audit/era5_minus_gauge_tests.csv", f"{ST}/era5_precip_drift.py", "Supplementary Fig. 3",
     "Step and period tests of the ERA5 minus gauge difference"),
    ("DR:audit/size_check_ols.csv", f"{ST}/size_check_ols.py", "Methods (false-positive rates of the tests)",
     "Monte-Carlo false-positive rates (alpha = 0.05 and 0.01) of the tests under trend-free AR(1) noise (Gaussian "
     "and count-like), for the series lengths and persistence of the paper; columns test, design, noise, phi"),
    ("DR:audit/size_check.csv", f"{ST}/size_check.py", "Methods (per-pixel Mann-Kendall test)",
     "Monte-Carlo false-positive rates (alpha = 0.05) of Mann-Kendall variants under trend-free AR(1) noise, by phi "
     "and n; p_trend is the per-pixel test of the paper (Hamed-Rao factor for a fitted AR(1) process); hr_pmk is "
     "the pymannkendall Hamed-Rao variant, which the paper does not use"),
    ("DR:audit/size_check_period_diff.csv", f"{ST}/size_check_period_diff.py", "Methods (false-positive rates)",
     "Monte-Carlo false-positive rate of the period-change test for the period designs used in the paper"),
    ("DR:audit/unit_series_persistence.csv", f"{ST}/unit_series_persistence.py", "Methods (persistence of the series)",
     "Lag-1 autocorrelation of the ERA5 compound series of every unit (residual about a cubic, and the bias-"
     "corrected within-period values used by the period-change test)"),
    ("DR:stations/heat_stations.csv", "analysis/stations/station_heat.py", "Supplementary Table 7; Methods",
     "GHCN-Daily stations: heatwave months at the station vs ERA5 and Berkeley Earth at its cell"),
    ("DR:stations/precip_stations.csv", "analysis/stations/station_precip.py", "supporting (station precipitation check, Table 4)",
     "GHCN-Daily stations: precipitation trends and station-P drought and compound months vs ERA5"),
    ("DR:africa/cpc_heat_check.csv", "analysis/africa/cpc_heat_check.py", "Supplementary Tables 7, 9",
     "Africa: heatwave months in ERA5, Berkeley Earth and NOAA CPC (gauge-based), 1979-2023"),
    ("DR:africa/cpc_heat_series.csv", "analysis/africa/cpc_heat_check.py", "supporting (series behind Supplementary Table 9)",
     "Annual series behind cpc_heat_check.csv"),
    ("DR:gauge_support/support_by_region.csv", "analysis/gauge_support/gauge_support.py", "Supplementary Table 10",
     "CRU TS and GPCC station support by AR6 region and decade"),
    ("DR:gauge_support/exceedance_by_decade.csv", "analysis/gauge_support/gauge_support.py",
     "supporting (Supplementary Tables 8, 10: variability of the gauge products)",
     "Share of cell-months with |SPEI-1| >= 1 (two_tailed) and SPEI-1 <= -1 (lower), by data set, group and decade"),
    ("DR:pet_choice/pet_by_class.csv", "analysis/pet_choice/pet_compare.py", "Methods",
     "FAO-56 ET0 vs ERA5 potential evaporation vs CRU TS PET vs ERA5 evaporation, by aridity class"),
    # ---- mechanism: precipitation vs evaporative demand
    ("DR:counterfactual_v2/detrended_cf_cubic.csv", "analysis/precip_vs_demand/detrended_counterfactual.py",
     "Figs 1, 5; Supplementary Table 11; Results text",
     "Parts of the change in drought and compound months carried by precipitation and by evaporative demand "
     "(variance-preserving design, cubic detrending), per data set and group"),
    ("DR:counterfactual_v2/detrended_cf_linear.csv", "analysis/precip_vs_demand/detrended_counterfactual.py",
     "Methods (sensitivity)", "As detrended_cf_cubic.csv with linear detrending"),
    ("DR:et0_drivers/et0_driver_trends.csv", "analysis/et0_drivers/et0_drivers_aridity.py",
     "Supplementary Table 12; Results text",
     "FAO-56 ET0 mean and OLS trend 1979-2025 by unit, and the part of the trend carried by the low-frequency "
     "change of each driver (temperature, humidity, shortwave and longwave radiation, wind, pressure)"),
    ("DR:et0_drivers/drought_driver_trends.csv", "analysis/et0_drivers/et0_drivers_aridity.py", "Results text",
     "Drought and compound change and trends with each ET0 driver's low-frequency change removed"),
    ("DR:south_asia/hadisdh_compare_units.csv", "analysis/south_asia/hadisdh_humidity.py",
     "Supplementary Table 13; Table 2",
     "Trends 1979-2024 of vapour pressure (e), specific humidity (q) and temperature in ERA5 and CRU TS vs "
     "HadISDH homogenised station data, on identical 5-deg boxes and months, by unit"),
    ("DR:south_asia/hadisdh_compare_boxes.csv", "analysis/south_asia/hadisdh_humidity.py", "supporting (Supplementary Table 13)",
     "The same per 5-deg HadISDH box"),
    ("DR:south_asia/hadisdh_compare_series.csv", "analysis/south_asia/hadisdh_humidity.py", "supporting (Supplementary Table 13)",
     "Annual humidity series behind the comparison"),
    ("DR:south_asia/hadisdh_scaled_units.csv", "analysis/south_asia/hadisdh_scaled_units.py",
     "Table 2 (station humidity); Supplementary Table 13; Results text (South Asia)",
     "Drought and compound change with ERA5's humidity trend scaled to the station (HadISDH) rate"),
    # ---- regions, deserts, aridity classes, modes, exposure, sampling
    ("DR:text_checks/desert_vs_host.csv", "analysis/text_checks/text_checks.py", "Fig. 6; Supplementary Table 3",
     "Each desert patch against its host region"),
    ("DR:text_checks/aridity_robust.csv", "analysis/text_checks/text_checks.py", "Supplementary Table 5",
     "Aridity-class changes under alternative dryland classifications"),
    ("DR:text_checks/cropland_pop_sig.csv", "analysis/text_checks/text_checks.py", "Fig. 7; Results text",
     "Shares of cropland and population in cells with a significant increase"),
    ("DR:text_checks/enso_period_change.csv", "analysis/text_checks/enso_period_change.py", "Results text (ENSO)",
     "Land-mean change and 1979-2025 trend with each ENSO phase's mean anomaly removed"),
    ("DR:text_checks/sampling_full_units.csv", "analysis/sampling/sampling_full_grid.py",
     "Supplementary Fig. 1; Supplementary Table 4; Supplementary Note 2",
     "Period means, change and trend by unit from four synoptic hours a day with daily ET0 (6h, the record of "
     "version 1.1.0), from all 24 hours with daily ET0 (24hd), and from all 24 hours with monthly ET0 (24h, this version)"),
    ("DR:text_checks/sampling_full_series.csv", "analysis/sampling/sampling_full_grid.py",
     "Supplementary Fig. 1", "Annual land-mean series of the same three records"),
    ("DR:text_checks/sampling_full_agreement.csv", "analysis/sampling/sampling_full_grid.py",
     "Supplementary Note 2", "Month-by-month and cell-by-cell agreement between the records"),
    ("DR:text_checks/sampling_full_inputs.txt", "analysis/sampling/sampling_full_grid.py",
     "Supplementary Note 2", "Differences in the inputs (Tmax, precipitation, evapotranspiration)"),
    ("DR:modes/aggregate_corr.csv", "analysis/climate_modes/modes.py", "Supplementary Table 14; Results text",
     "Detrended correlations of land, class and regional compound series with six climate modes"),
    ("DR:modes/pixel_corr_fdr.csv", "analysis/climate_modes/modes.py", "Supplementary Table 14",
     "Land shares with a significant per-pixel correlation (10% false-discovery rate)"),
    ("DR:modes/pixel_regression.csv", "analysis/climate_modes/modes.py", "Results text", "Summary of the per-pixel regression of compound anomalies on all modes (e.g. land-mean R2)"),
    ("DR:modes/trend_leakage.csv", "analysis/climate_modes/modes.py", "Supplementary Table 14; Results text",
     "Land-mean trend 1979-2022 before and after removing the modes"),
    ("DR:modes/lead_corr.csv", "analysis/climate_modes/modes.py", "Supplementary Table 14", "Correlation of a season's compound count with a preceding season's mode index"),
    ("DR:exposure/decomposition_by_unit.csv", "analysis/exposure/exposure_decomposition.py",
     "Fig. 7; Supplementary Table 15; Results text",
     "Exposure change split into hazard, population and interaction (symmetric split), by unit and hazard data set"),
    ("DR:exposure/exposure_summary.csv", "analysis/exposure/exposure.py", "Supplementary Table 15; Results text",
     "Exposure (person-months per year) with annual, fixed-2025 and LandScan-fixed population, by hazard data set"),
    ("DR:exposure/isimip_vs_hyde.csv", "analysis/exposure/isimip_crosscheck.py", "Supplementary Table 15",
     "Exposure with ISIMIP3a population vs HYDE 3.5"),
    # ---- figure cache and tables of the pipeline (scripts/11)
    ("FIG:nature/cache/fields.nc", "scripts/11_tables_and_cache.py cache", "Figs 2, 5-7; Supplementary Figs 2, 8",
     "0.25-deg fields: land, aridity index, desert and dryland masks, AR6 index, mean / early / late / change of "
     "compound, heat and drought months, desert-patch ids, ENSO composites, cropland fractions, LandScan 2024"),
    ("FIG:nature/cache/series.csv", "scripts/11_tables_and_cache.py cache", "Figs 1, 3, 5",
     "Annual area-weighted series (land, aridity classes, drylands)"),
    ("FIG:nature/cache/regional_series.csv", "scripts/11_tables_and_cache.py cache", "Fig. 4; Supplementary Figs 5-6",
     "Annual series for the 44 AR6 land regions"),
    ("FIG:nature/cache/patch_series.csv", "scripts/11_tables_and_cache.py cache", "Supplementary Fig. 7",
     "Annual series for the 15 desert patches"),
    ("FIG:nature/cache/patches.json", "scripts/11_tables_and_cache.py cache", "Fig. 6; Supplementary Fig. 7; Supplementary Table 3",
     "Desert-patch letters, names and host regions"),
    ("FIG:nature/cache/enso_series.csv", "scripts/11_tables_and_cache.py cache", "Supplementary Fig. 8",
     "ENSO phase per year and detrended land series"),
    ("FIG:nature/cache/example_pixel.json", "scripts/11_tables_and_cache.py cache", "Fig. 1",
     "Example cell for the study-design schematic"),
    ("FIG:tables/aridity_class_stats.csv", "scripts/11_tables_and_cache.py tables", "Fig. 5a (area shares)",
     "Aridity-class areas and statistics (the figure uses the land-area shares)"),
    ("FIG:tables/aridity_driver_decomposition.csv", "scripts/11_tables_and_cache.py decomp", "Fig. 5h",
     "Probability of a drought month with and without a heatwave month, by aridity class"),
    ("FIG:tables/regional_stats.csv", "scripts/11_tables_and_cache.py tables", "Fig. 5 (region colours); Results text",
     "Per AR6 region: area-weighted aridity index and summary statistics"),
    ("FIG:tables/global_stats.csv", "scripts/11_tables_and_cache.py tables", "figure code input (Fig. 1)",
     "Global-series statistics (Theil-Sen, Hamed-Rao, Pettitt) loaded by shared figure "
     "code; the paper does not report these statistics (its numbers are in S1_units_era5.csv)"),
    ("FIG:tables/enso_global_stats.csv", "scripts/11_tables_and_cache.py enso", "Supplementary Fig. 8",
     "Compound frequency by ENSO phase, with tests against the other phases and the RONI correlation"),
    ("FIG:tables/onset_order_null.csv", "scripts/11_tables_and_cache.py enso",
     "Supplementary Table 2; Supplementary Note 1", "Onset order (heat- vs drought-leading) against its null"),
]
CELLS = [("DR:same_window/cells_W1_1951_2020.npz", f"{SW}/run_common.py"),
         ("DR:same_window/cells_W2_1983_2020.npz", f"{SW}/run_common.py")]


def _src_dst(tag):
    kind, rel = tag.split(":", 1)
    if kind == "DR":
        return DR / rel, f"{ARCHIVE_DR}/{rel}"
    return FIGM / rel, f"figures/manuscript/{rel}"


def _skip(path: Path) -> bool:
    if path.exists():
        print(f"  exists, skipped: {path.name}", flush=True)
        return True
    return False


def _clean(ds):
    return ds.drop_vars([v for v in ("number",) if v in ds.coords])


# --------------------------------------------------------------------------------------------------------------- #
def monthly_flags(out: Path) -> Path:
    path = out / "monthly_flags_1950_2025.nc"
    if _skip(path):
        return path
    src = _clean(xr.open_zarr(C.compound_zarr(BASE, TS, CALIB)))
    ds = xr.Dataset(coords=src.coords)
    enc = {}
    for v, desc in FLAG_META.items():
        print(f"  L5 {v}", flush=True)
        da = src[v].load()
        da.attrs = dict(long_name=desc, flag_values="0 1", flag_meanings="no yes", units="1",
                        missing="-1 on disk (NaN when decoded): SPEI-1 undefined and the "
                                "flag is not settled by heat status")
        ds[v] = da
        enc[v] = dict(dtype="int8", _FillValue=-1, chunksizes=(120, 91, 180), **ZLIB)
    ds.attrs = dict(title="Monthly heatwave, drought and compound flags, 1950-2025", **GLOBAL_ATTRS)
    ds.to_netcdf(path, encoding=enc)
    return path


def masks(out: Path) -> Path:
    path = out / "masks_era5_grid.nc"
    if _skip(path):
        return path
    print("  masks", flush=True)
    ctx = mf._Ctx()
    lat, lon = ctx.lat, ctx.lon
    dims = ("latitude", "longitude")
    ai = ctx.ai
    ai_cls = np.where(np.isfinite(ai), np.digitize(ai, drylands.AI_CLASS_EDGES[1:-1]), -1)
    patches, _ = mf._build_dryland_patches(ctx)
    pid = np.full(ctx.land.shape, -1, dtype=np.int8)
    for i, p in enumerate(patches):
        pid[p["mask"]] = i
    ds = xr.Dataset(
        {
            "analysis_land": (dims, ctx.land.values.astype("int8"), dict(
                long_name="land used for every statistic in the paper (Natural Earth land, "
                          "excluding Antarctica south of 60S)")),
            "aridity_index": (dims, ai.astype("float32"), dict(
                long_name="aridity index P/PET, ERA5 1950-2025 climatological means", units="1")),
            "aridity_class": (dims, ai_cls.astype("int8"), dict(
                long_name="aridity class", flag_values="0 1 2 3 4",
                flag_meanings=" ".join(s.replace(" ", "_") for s in drylands.AI_CLASS_LABELS),
                class_edges=str(drylands.AI_CLASS_EDGES), missing="-1")),
            "koppen_BW": (dims, ctx.desert.astype("int8"), dict(
                long_name="Koppen-Geiger BW (desert), Beck et al. 2018, regridded")),
            "koppen_B": (dims, ctx.arid_all.astype("int8"), dict(
                long_name="Koppen-Geiger B group (desert + steppe), Beck et al. 2018, regridded")),
            "dryland_patch": (dims, pid, dict(
                long_name="dryland patch id (-1 = none)",
                patch_letters=" ".join(p["letter"] for p in patches),
                patch_names="; ".join(p["name"] for p in patches))),
        },
        coords=dict(latitude=lat, longitude=lon),
    )
    ds.attrs = dict(title="Masks and classes on the ERA5 0.25 deg grid", **GLOBAL_ATTRS)
    ds.to_netcdf(path, encoding={v: dict(**ZLIB) for v in ds.data_vars})
    return path


def maps(out: Path) -> Path:
    """Per-pixel period means and change (as mapped in Fig. 2) and the per-pixel trend tests."""
    path = out / "change_and_significance_1950_2025.nc"
    if _skip(path):
        return path
    print("  change and significance maps", flush=True)
    F = xr.open_dataset(FIGM / "nature/cache/fields.nc")
    PX = np.load(DR / "pixel_significance/pixel_tests_era5.npz")
    cell = PX["cell"]
    shape = F["land"].shape
    dims = ("latitude", "longitude")
    ds = xr.Dataset(coords=dict(latitude=F.latitude.values, longitude=F.longitude.values))
    unit = "event-months yr-1 (months per year)"
    for v in ("compound", "heat", "drought"):
        for k, ln in (("mean", "mean annual frequency, 1950-2025"), ("early", "mean annual frequency, 1950-1979"),
                      ("late", "mean annual frequency, 1996-2025"), ("change", "change, 1996-2025 minus 1950-1979")):
            ds[f"{v}_{k}"] = (dims, F[f"{v}_{k}"].values.astype("float32"), dict(long_name=f"{v} months: {ln}", units=unit))
        for w in ("1950-2025", "1979-2025"):
            tag = w.replace("-", "_")
            z = np.full(shape[0] * shape[1], np.nan, np.float32)
            p = np.full_like(z, np.nan)
            s = np.full(z.size, -1, np.int8)
            z[cell], p[cell] = PX[f"{v}_{w}_z"], PX[f"{v}_{w}_p"]
            s[cell] = np.where(np.isfinite(PX[f"{v}_{w}_z"]), PX[f"{v}_{w}_sigfdr"].astype(np.int8), -1)
            ds[f"{v}_mk_z_{tag}"] = (dims, z.reshape(shape), dict(
                long_name=f"{v}: Mann-Kendall z of the annual count, {w}, variance inflated for lag-1 "
                          "autocorrelation (AR(1) model, bias-corrected)", units="1"))
            ds[f"{v}_mk_p_{tag}"] = (dims, p.reshape(shape), dict(long_name=f"{v}: two-sided p of mk_z, {w}", units="1"))
            ds[f"{v}_fdr_significant_{tag}"] = (dims, s.reshape(shape), dict(
                long_name=f"{v}: 1 where the trend test is significant at a 10% false-discovery rate over land "
                          f"(Benjamini-Hochberg), {w}; sign from mk_z", flag_values="0 1", missing="-1"))
    ds.attrs = dict(
        title="Per-pixel change and trend significance of compound, heatwave and drought months, 1950-2025",
        figure="Fig. 2 maps *_change; the stippling is *_fdr_significant_1950_2025 == 0",
        consistency_note=("The *_mean/early/late/change fields are those mapped in Fig. 2 (from the monthly flags). The trend "
              "tests use the annual series in analysis_data/swap/era5_1950_2025_cells.npz (paper_results.zip), "
              "which differ from them at 17 (compound) and 43 (drought) of 247,495 land cells by one month in a "
              "30-year mean; land means agree to five decimals."),
        domain="tests on the analysis-land cells only (land excluding Antarctica); NaN / -1 elsewhere",
        **GLOBAL_ATTRS)
    enc = {k: dict(**ZLIB) for k in ds.data_vars}
    ds.to_netcdf(path, encoding=enc)
    return path


def hyde(out: Path) -> Path:
    path = out / "hyde35_population_cropland_1950_2025.nc"
    if not _skip(path):
        shutil.copy2(DR / "exposure/hyde35_population_cropland_1950_2025.nc", path)   # written by land_cells.py
    return path


def landscan(out: Path) -> Path:
    path = out / "landscan_population_2024.nc"
    if _skip(path):
        return path
    src = xr.open_dataset(drylands.DATA_AUX / "population_landscan_2024.nc")
    ds = src[["pop"]].load()
    ds["pop"].attrs = dict(long_name="LandScan Global 2024 ambient population", units="persons per grid cell")
    ds.attrs = dict(src.attrs, title="LandScan Global 2024 population on the ERA5 0.25-deg grid",
                    use="fixed-population check of the exposure (Methods)",
                    licence="LandScan Global, Oak Ridge National Laboratory, CC BY 4.0")
    ds.to_netcdf(path, encoding={"pop": dict(**ZLIB)})
    return path


def _copy_set(items, dest: Path):
    for tag, *_ in items:
        s, d = _src_dst(tag)
        assert s.exists(), f"missing {s}"
        (dest / d).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(s, dest / d)


def results(out: Path) -> Path:
    dest = out / "paper_results"
    if _skip(dest):
        return dest
    dest.mkdir()
    _copy_set(RESULTS, dest)
    with open(dest / ARCHIVE_DR / "MANIFEST.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "made_by", "used_in_paper", "description"])
        for tag, made_by, used, desc in RESULTS:
            w.writerow([_src_dst(tag)[1], made_by, used, desc])
    print(f"  paper_results: {len(RESULTS)} files", flush=True)
    return dest


def cells(out: Path) -> Path:
    dest = out / "alternative_data_cells"
    if _skip(dest):
        return dest
    dest.mkdir()
    _copy_set(CELLS, dest)
    return dest


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    steps = {"flags": monthly_flags, "masks": masks, "maps": maps, "hyde": hyde, "landscan": landscan,
             "results": results, "cells": cells}
    for name in sys.argv[2:] or list(steps):
        steps[name](out)
    print("done", flush=True)
