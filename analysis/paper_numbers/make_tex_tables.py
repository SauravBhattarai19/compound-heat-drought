"""LaTeX bodies of main-text Table 1 (regions) and Table 2 (aridity classes) under the revision's metric policy,
generated from the CSVs so no number is transcribed by hand (2026-11-16).
  Table 1: ten AR6 regions with the largest compound change 1950-1979 -> 1996-2025 (S1), plus South Asia; early/late
           means, change [95% CI], OLS trend 1979-2025 (since 2026-12-02; was Theil-Sen), and the number of the five W1
           data sets (S2) in which the change is a significant increase.
  Table 2: aridity classes and drylands: land share (submitted Table 2), compound early/late/change (%), trend
           1979-2025 (OLS), range of the % change across the five W1 data sets (S2 summary), compound change with ERA5's
           humidity trend rescaled to HadISDH (F step 5; central value only since 2026-12-02: with the AR(1)-adjusted t
           interval of the ERA5 - HadISDH trend difference the range is uninformative in semi-arid land), heatwave and
           drought change (S1).
Outputs: analysis_data/paper_numbers/table1_regional.tex, table2_aridity.tex
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DR = ROOT / "analysis_data"
S1 = pd.read_csv(DR / "paper_numbers/S1_units_era5.csv")
S2 = pd.read_csv(DR / "paper_numbers/S2_units_across_W1.csv")
S2s = pd.read_csv(DR / "paper_numbers/S2_units_across_W1_summary.csv")
HS = pd.read_csv(DR / "south_asia/hadisdh_scaled_units.csv")
DAG = "$^{\\dagger}$"
NAME = {"SAH": "Sahara", "NEAF": "N. Eastern Africa", "SEAF": "S. Eastern Africa", "ARP": "Arabian Peninsula",
        "MDG": "Madagascar", "WSAF": "W. Southern Africa", "MED": "Mediterranean", "WCA": "W.C. Asia",
        "CAF": "Central Africa", "SCA": "S. Central America", "SES": "S.E. South America", "SAS": "South Asia"}


def f2(x): return f"{x:.2f}".replace("-", "$-$")


# ---- Table 1 ---------------------------------------------------------------------------------------------------
r = S1[(S1.kind == "AR6") & (S1["var"] == "compound")].set_index("unit")
n5 = S2s[(S2s.kind == "AR6") & (S2s["var"] == "compound")].set_index("unit")["n_sig_increase_change"]
top = list(r.sort_values("change", ascending=False).index[:10])
lines = []
for u in top + ["SAS"]:
    x = r.loc[u]
    ch = f2(x.change) + ("" if x.p_change < 0.05 else DAG) + f" [{f2(x.change_lo)}, {f2(x.change_hi)}]"
    t = f"{x.tr79:.2f}".replace("-", "$-$") + ("" if x.p79 < 0.05 else DAG)
    if u == "SAS":
        lines.append("\\midrule")
    lines.append(f"{NAME[u] + (' (lowest)' if u == 'SAS' else ''):24s} & {f2(x.early)} & {f2(x.late)} & {ch} & {t} & {int(n5[u])} \\\\")
assert r.loc["SAS", "change"] == r["change"].min()
(DR / "paper_numbers/table1_regional.tex").write_text("\n".join(lines) + "\n")

# ---- Table 2 ---------------------------------------------------------------------------------------------------
_E = np.load(DR / "paper_numbers/land_cells_1950_2025.npz"); _w = np.cos(np.deg2rad(_E["lat"][_E["cell"] // 1440])); _ai = _E["ai"]
sh = lambda lo, hi: 100 * _w[(_ai >= lo) & (_ai < hi)].sum() / _w.sum()            # land shares from the aridity index of this record (2027-01-01)
LAND = {"hyper-arid": ("Hyper-arid", "0.00--0.05", sh(0, .05)), "arid": ("Arid", "0.05--0.20", sh(.05, .2)),
        "semi-arid": ("Semi-arid", "0.20--0.50", sh(.2, .5)), "dry sub-humid": ("Dry sub-humid", "0.50--0.65", sh(.5, .65)),
        "humid": ("Humid", "$\\ge$0.65", sh(.65, np.inf)), "drylands (AI<0.65)": ("Drylands", "$<$0.65", sh(0, .65))}
HSK = {"drylands (AI<0.65)": "drylands"}
lines = []
for u, (lab, air, land) in LAND.items():
    g = lambda v, c: S1[(S1.kind == "aridity") & (S1.unit == u) & (S1["var"] == v)][c].iloc[0]
    s2 = S2s[(S2s.kind == "aridity") & (S2s.unit == u) & (S2s["var"] == "compound")].iloc[0]
    h = HS[(HS.unit == HSK.get(u, u)) & (HS["var"] == "compound")].set_index("case")["change"]
    if u == "drylands (AI<0.65)":
        lines.append("\\midrule")
    lines.append(f"{lab:14s} & {air} & {land:.1f} & {f2(g('compound', 'early'))} & {f2(g('compound', 'late'))} & "
                 f"{f2(g('compound', 'change'))} ({g('compound', 'pct'):.0f}\\%) & {g('compound', 'tr79'):.2f} & "
                 f"{s2.pct_min:.0f}--{s2.pct_max:.0f}\\% & {f2(h['HadISDH'])} & "
                 f"{f2(g('heat', 'change'))} & {f2(g('drought', 'change'))} ({g('drought', 'pct'):.0f}\\%) \\\\")
    for v in ("compound", "heat", "drought"):
        assert g(v, "p_change") < 0.05 and g(v, "p79") < 0.05, (u, v)          # all significant: no daggers needed
(DR / "paper_numbers/table2_aridity.tex").write_text("\n".join(lines) + "\n")
print((DR / "paper_numbers/table1_regional.tex").read_text()); print((DR / "paper_numbers/table2_aridity.tex").read_text())
