# The paper's numbers and tables

Run every script from the repository root, e.g. `python analysis/paper_numbers/<script>`.

| Script | What it does | Writes (under `analysis_data/`) | In the paper |
|---|---|---|---|
| `paper_tables.py` | Every reported unit (land, aridity classes, drylands, 44 AR6 regions, 15 desert patches, person- and cropland-weighted land) with the paper's metrics. S1: ERA5. S2 and S3: every data set on the common windows | `paper_numbers/S1_units_era5.csv`, `S2_*.csv`, `S3_*.csv` | Tables 1–2; Figs 3–6; Supplementary Tables 1, 3, 15 |
| `land_cells.py` | Small per-cell inputs of the figures, and the HYDE 3.5 layers on the ERA5 grid | `paper_numbers/land_cells_1950_2025.npz`, `exposure/hyde35_population_cropland_1950_2025.nc` | Figs 1, 3–7 |
| `make_tex_tables.py` | Tables 1 and 2 (LaTeX) | `paper_numbers/table1_regional.tex`, `table2_aridity.tex` | Tables 1–2 |
| `make_si_tables.py` | Supplementary Tables 1 and 3–15 (LaTeX), one file per table | `paper_numbers/si_tables/*.tex` | Supplementary Tables |
| `methods_numbers.py` | Numbers quoted in the Methods and Supplementary Note 1 (variance shares, persistence). Needs `cache/era5_land.npz` and `sampling/compare_24h.py all24_monthlyPET` | printed | Methods; Supplementary Note 1 |
| `results_text_numbers.py` | Prints every number quoted in the Results | `paper_numbers/results_text_numbers.txt` | Results |

`make_tex_tables.py`, `make_si_tables.py` and `results_text_numbers.py` need only the archived results (section A of
the main README). `paper_tables.py` and `land_cells.py` need the input caches of `alternative_data/`, `same_window/`
and `exposure/`.
