"""Supplementary Tables of the R1 revision, generated from the analysis CSVs (2026-12-01).

Writes one LaTeX file per table to analysis_data/paper_numbers/si_tables/<label>.tex, so the tables can be
regenerated whenever a number changes. Every number comes from a CSV written by a
script in analysis/ (sources in each caption's comment line). New or rewritten tables are wrapped in
revblock (shown blue in the marked-up build).

Run from the repo root: python3 analysis/paper_numbers/make_si_tables.py
"""
import re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DR = ROOT / "analysis_data"
A = ROOT / "analysis"
SI = DR / "paper_numbers" / "si_tables"

S1 = pd.read_csv(DR / "paper_numbers/S1_units_era5.csv")
S2s = pd.read_csv(DR / "paper_numbers/S2_units_across_W1_summary.csv")
NAMES = dict(zip(S1.unit, S1.full_name))


def f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "--"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") or "-" in s else s


def fp(p):
    if not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def dag(p):
    return "" if p < 0.05 else "$^{\\dagger}$"


def tex_name(s):
    return s.replace("&", "\\&").replace("–", "--")


def S1row(kind, unit, var):
    r = S1[(S1.kind == kind) & (S1.unit == unit) & (S1["var"] == var)]
    return r.iloc[0] if len(r) else None


def nsig(kind, unit, var="compound"):
    r = S2s[(S2s.kind == kind) & (S2s.unit == unit) & (S2s["var"] == var)]
    return int(r.n_sig_increase_change.iloc[0]) if len(r) else None


T = {}

# ---------------------------------------------------------------- tab:full (44 AR6 regions)
rows = []
for _, r in S1[(S1.kind == "AR6") & (S1["var"] == "compound")].sort_values("change", ascending=False).iterrows():
    h, d = S1row("AR6", r.unit, "heat"), S1row("AR6", r.unit, "drought")
    rows.append(f"{r.unit} & {tex_name(r.full_name)} & {f(r.early)} & {f(r.late)} & {f(r.change, sign=True)}{dag(r.p_change)} "
                f"& [{f(r.change_lo)}, {f(r.change_hi)}] & {fp(r.p_change)} & {f(r.tr79, 3)}{dag(r.p79)} "
                f"& {f(h.change, sign=True)}{dag(h.p_change)} & {f(d.change, sign=True)}{dag(d.p_change)} "
                f"& {nsig('AR6', r.unit)} \\\\")
hdr = ("Abbrev. & Region & Early & Late & Change & 95\\% CI & $p$ & Trend 1979--2025 & "
       "Heat change & Drought change & Data sets \\\\")
T["tab:full"] = rf"""\begin{{revblock}}
\begin{{landscape}}
\footnotesize
\setlength{{\tabcolsep}}{{2.2pt}}
\begin{{longtable}}{{llccccccccc}}
\caption{{\textbf{{Compound, heatwave, and drought months for all 44 non-Antarctic AR6 land regions.}}\revtag{{R1.6, R3.6}}
Sorted by the change in compound months. Early (1950--1979) and late (1996--2025) means and their change, with its 95\%
confidence interval and $p$, are in event-months\,yr$^{{-1}}$. The least-squares trend over 1979--2025 is in
event-months\,decade$^{{-1}}$, and the heatwave and drought changes are in months\,yr$^{{-1}}$. All tests are corrected for
lag-1 autocorrelation (main-text Methods). Data sets: number of the five precipitation and evaporative-demand data sets of Supplementary
Table~\ref{{tab:robust}} with a significant compound increase.
$^{{\dagger}}$: $p\ge0.05$.}}
\label{{tab:full}}\\
\toprule
{hdr}
\midrule
\endfirsthead
\toprule
{hdr}
\midrule
\endhead
\midrule
\multicolumn{{11}}{{r}}{{\emph{{continued on next page}}}} \\
\endfoot
\bottomrule
\endlastfoot
""" + "\n".join(rows) + r"""
\end{longtable}
\end{landscape}
\end{revblock}"""

# ---------------------------------------------------------------- tab:patches
pj = pd.read_json(ROOT / "figures/manuscript/nature/cache/patches.json").set_index("name")
dv = pd.read_csv(DR / "text_checks/desert_vs_host.csv").set_index("desert")
rows = []
for _, r in S1[(S1.kind == "desert") & (S1["var"] == "compound")].sort_values("change", ascending=False).iterrows():
    n = r.unit
    host = dv.loc[n]
    px = f"{int(pj.loc[n, 'size']):,}".replace(",", "{,}")
    rows.append(f"{pj.loc[n, 'letter']} & {tex_name(n)} & {px} & {f(r.early)} & {f(r.late)} & "
                f"{f(r.change, sign=True)}{dag(r.p_change)} & [{f(r.change_lo)}, {f(r.change_hi)}] & {fp(r.p_change)} & "
                f"{f(r.tr79, 3)}{dag(r.p79)} & {nsig('desert', n)} & {host.host} ({f(host.host_change, sign=True)}) \\\\")
T["tab:patches"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Compound months in the 15 named-desert dryland patches.}\revtag{R1.6, R3.6} All 15 patches (main-text
Fig.~\ref{M-fig:drylandpatches}), sorted by the change. Early (1950--1979) and late (1996--2025) means and their change,
with its 95\% confidence interval and $p$, are in event-months\,yr$^{-1}$. The least-squares trend over 1979--2025 is in
event-months\,decade$^{-1}$. Data sets: number of the five data sets of Supplementary
Table~\ref{tab:robust} in which the change is a significant increase. Host: AR6 region holding most of the patch,
with its change. $^{\dagger}$: $p\ge0.05$.}
\label{tab:patches}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llccccccccl}
\toprule
Letter & Patch & Pixels & Early & Late & Change & 95\% CI & $p$ & Trend 1979--2025 & Data sets & Host (change) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:aridityrobust
ar = pd.read_csv(DR / "text_checks/aridity_robust.csv")
LAB = {"hyper-arid": "Hyper-arid", "arid": "Arid", "semi-arid": "Semi-arid", "dry sub-humid": "Dry sub-humid",
       "humid": "Humid", "drylands (AI<0.65)": "Drylands (AI$<$0.65)", "desert (BW)": "Desert (BW)",
       "steppe (BS)": "Steppe (BS)", "other climates": "Other climates"}
rows = []
for dname, g in ar.groupby("definition", sort=False):
    title = {"AI 1950-2025 (main text)": "AI 1950--2025 (main text)", "AI 1950-1979": "AI 1950--1979",
             "AI 1961-1990": "AI 1961--1990", "Koppen-Geiger": "K\\\"oppen--Geiger"}[dname]
    rows.append("\\addlinespace\n\\multicolumn{7}{l}{\\emph{" + title + "}}\\\\")
    for _, r in g.iterrows():
        rows.append(f"\\quad {LAB[r.cls]} & {r.land_pct:.1f} & {f(r.compound_change, sign=True)} [{f(r.compound_lo)}, {f(r.compound_hi)}] "
                    f"& {r.compound_pct:.0f}\\% & {f(r.compound_tr79, 3)} & {f(r.heat_change, sign=True)} & "
                    f"{f(r.drought_change, sign=True)}{dag(r.drought_p_change)} \\\\")
kp = ar[ar.definition == "AI 1950-1979"].keep_class.iloc[0] * 100
kp2 = ar[ar.definition == "AI 1961-1990"].keep_class.iloc[0] * 100
T["tab:aridityrobust"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Aridity-class changes under alternative dryland classifications.}\revtag{R1.6} The main-text Aridity Index
(AI~$=P/PET$) uses the same ERA5 fields and years as SPEI. The 1950--1979 and 1961--1990 AIs precede most of the change,
and the K\"oppen--Geiger classes\cite{Beck2018} use none of the ERA5 inputs. Land share in \% of non-Antarctic land
(area-weighted). Change: 1996--2025 minus 1950--1979 mean (95\% confidence interval) and relative change; trend:
least squares, 1979--2025, months\,decade$^{-1}$. Every compound and heatwave change and trend is significant
($p<0.001$); $^{\dagger}$: $p\ge0.05$. With the 1950--1979 (1961--1990) AI, """ + f"{kp:.1f}\\% ({kp2:.1f}\\%)" + r""" of land keeps its
main-text class, and the order of the class changes is the same.}
\label{tab:aridityrobust}
\begin{tabular}{lcccccc}
\toprule
 & & \multicolumn{3}{c}{Compound months} & Heatwave & Drought \\
\cmidrule(lr){3-5}
Class & Land (\%) & Change [95\% CI] & Relative & Trend 1979--2025 & change & change \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:robust (same window, all records)
w1 = pd.read_csv(DR / "same_window/table_W1_1951_2020.csv")
o1 = pd.read_csv(DR / "same_window/obs1deg_W1_table.csv")
w2 = pd.read_csv(DR / "same_window/table_W2_1983_2020.csv")
GR = ["land", "hyper-arid", "drylands", "humid"]
_c = lambda t: f"{int(t[t.group == 'land'].n_cells.max()):,}".replace(",", "{,}")
NC = [_c(w1), _c(o1), _c(w2[w2.cells == "common"]), _c(w2[w2.cells == "tamsat"])]            # cell counts quoted in the captions


def rec_row(label, sub, dsub=None):
    a = sub[(sub.key == "actual") & (sub["var"] == "compound")].set_index("group")
    assert (a.loc[GR, "p_change"] < 0.001).all(), (label, a.loc[GR, "p_change"])      # caption: every change p < 0.001
    pc = " & ".join(f"{a.loc[g, 'pct']:+.0f}\\%" for g in GR)
    ratio = a.loc["hyper-arid", "change"] / a.loc["humid", "change"]           # ratio of absolute period changes
    RATIOS[label] = ratio
    dsub = sub if dsub is None else dsub
    d = dsub[(dsub.key == "actual") & (dsub["var"] == "drought")].set_index("group")
    return (f"{label} & {pc} & {ratio:.1f} & {f(a.loc['land', 'tr79'], 2)} & {f(d.loc['land', 'tr79'], 2)} \\\\")


rows, RATIOS = [], {}
DESC = {"ERA5": "ERA5 ($P$, $PET$)", "CRU-P": "CRU-P (CRU $P$, ERA5 $PET$)", "CRU-full": "CRU-full (CRU $P$ and $PET$)",
        "GPCC-P": "GPCC-P (GPCC $P$, ERA5 $PET$)", "ERA5-pev": "ERA5-pev (ERA5 $P$, potential evaporation)"}
rows.append("\\addlinespace\n\\multicolumn{8}{l}{\\emph{0.25$^\\circ$, heatwaves from ERA5 (common cells, 1951--2020)}}\\\\")
for dset in ["ERA5", "CRU-P", "CRU-full", "GPCC-P", "ERA5-pev"]:
    rows.append(rec_row(DESC[dset], w1[w1.data == dset]))
rows.append("\\addlinespace\n\\multicolumn{8}{l}{\\emph{1$^\\circ$ heat $\\times$ drought records (common cells, 1951--2020)}}\\\\")
for (h, d), lab in [(("ERA5", "ERA5"), "ERA5 $\\times$ ERA5"), (("Berkeley", "ERA5"), "Berkeley $\\times$ ERA5"),
                    (("ERA5", "CRU"), "ERA5 $\\times$ CRU"), (("ERA5", "GPCC+CRU-PET"), "ERA5 $\\times$ GPCC/CRU-$PET$"),
                    (("Berkeley", "CRU"), "\\textbf{Berkeley $\\times$ CRU (no ERA5)}"),
                    (("Berkeley", "GPCC+CRU-PET"), "\\textbf{Berkeley $\\times$ GPCC/CRU-$PET$ (no ERA5)}")]:
    dd = o1[(o1.drought == d) & (o1["var"] == "drought")]
    rows.append(rec_row(lab, o1[(o1.heat == h) & (o1.drought == d)], dd.drop_duplicates("group")))
# W2
w2c = w2[(w2.cells == "common") & (w2.key == "actual") & (w2["var"] == "compound") & (w2.group == "land")].set_index("data")
w2line = "; ".join(f"{k} {w2c.loc[k, 'pct']:+.0f}\\% ({f(w2c.loc[k, 'tr_full'], 2)})" for k in ["ERA5", "CRU-P", "CRU-full", "GPCC-P", "CHIRPS-P"])
cpc = pd.read_csv(DR / "africa/cpc_heat_check.csv").set_index("unit")
# GHCN-Daily heatwave-month check (stations/station_heat.py): every station, with the United States split by network
hs_ = pd.read_csv(DR / "stations/heat_stations.csv")
net = np.where(~hs_.id.str.startswith("US"), "nonUS", np.where(hs_.id.str.startswith("USW"), "USW", "USC"))
def _st(k):
    g = hs_[net == k]
    return len(g), 100 * (g.ch_st > 0).mean(), 100 * ((g.ch_st > 0) == (g.ch_e5 > 0)).mean(), g.ch_st.mean(), g.ch_e5.mean(), g.ch_be.mean()
N_NUS, P_NUS, S_NUS, *_ = _st("nonUS"); N_USW, P_USW, *_ = _st("USW"); N_USC, P_USC, _, C_ST, C_E5, C_BE = _st("USC")
_n = lambda x: f"{x:,}".replace(",", "{,}")
STATION_TEXT = (f"Of the {_n(len(hs_))} long GHCN-Daily stations, {_n(N_NUS)} lie outside the United States. Of these, {P_NUS:.0f}\\% show "
                f"more heatwave months in 1994--2023 than in 1961--1990, and {S_NUS:.0f}\\% have the same sign as ERA5. In the United "
                f"States, GHCN-Daily\\cite{{Menne2012}} includes the unhomogenised Cooperative Observer network, with documented changes of "
                f"observation time and instruments\\cite{{Menne2009}}. There, {P_USW:.0f}\\% of the {N_USW} first-order and {P_USC:.0f}\\% of the "
                f"{_n(N_USC)} cooperative stations show more heatwave months. At the cooperative stations the mean change "
                f"({C_ST:.2f} months\\,yr$^{{-1}}$) is a third of that in ERA5 ({C_E5:.2f}) and in Berkeley Earth at the same locations ({C_BE:.2f})")
assert abs(C_ST / C_E5 - 1 / 3) < 0.05 and abs(C_ST / C_BE - 1 / 3) < 0.05
T["tab:robust"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{The compound record with alternative precipitation, evaporative-demand, and temperature data on a common
window.}\revtag{R1.3b, R2.2, E.1} Each record keeps the definition of the main text (SPEI-1 refitted for each data set;
Methods). Columns give the relative change of the mean annual number of compound months between 1951--1980 and
1991--2020 (every change is significant, $p<0.001$). They also give the ratio of the hyper-arid to the humid-land change
and the 1979--2020 least-squares trend of compound and drought months (event-months\,decade$^{-1}$). 0.25$^\circ$
records share """ + NC[0] + r""" land cells; 1$^\circ$ records share the """ + NC[1] + r""" Berkeley Earth cells (93\% of land). Over
1983--2020 on $60^\circ$S--$60^\circ$N (""" + NC[2] + r""" cells), the land compound change is taken between 1983--2001 and
2002--2020. This change (and the 1983--2020 trend) is: """ + w2line + r""". CHIRPS-P uses CHIRPS $P$ with ERA5 $PET$.
Heat checks: the land-mean annual heatwave-month series of ERA5 and Berkeley Earth correlate at $r=0.99$ (1951--2023).
""" + STATION_TEXT + r""". Over Africa, the 1979--2023
heatwave-month trend is """ + f"{cpc.loc['Africa (kept cells)', 'ERA5_tr']:.2f}" + r""" (ERA5), """ + f"{cpc.loc['Africa (kept cells)', 'Berkeley_tr']:.2f}" + r""" (Berkeley Earth), and
""" + f"{cpc.loc['Africa (kept cells)', 'CPC_tr']:.2f}" + r""" months\,decade$^{-1}$ (CPC station analysis; Supplementary Table~\ref{tab:africaheat}).}
\label{tab:robust}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{5}{c}{Compound change, 1951--1980 to 1991--2020} & \multicolumn{2}{c}{Trend 1979--2020, land} \\
\cmidrule(lr){2-6}\cmidrule(lr){7-8}
Record & Land & Hyper-arid & Drylands & Humid & Hyper-arid/humid & Compound & Drought \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:shape
b7 = pd.read_csv(A / "record_shape/7_shape_models.csv")
b7 = b7[(b7.group == "land") & (b7["var"] == "compound")].set_index("data")
acc1 = pd.read_csv(DR / "same_window/accel_W1_1951_2020.csv"); acc1 = acc1[(acc1.group == "land") & (acc1["var"] == "compound")].set_index("data")
acc2 = pd.read_csv(DR / "same_window/accel_W2_1983_2020.csv"); acc2 = acc2[(acc2.group == "land") & (acc2["var"] == "compound")].set_index("data")
oac = pd.read_csv(DR / "same_window/obs1deg_W1_accel.csv"); oac = oac[(oac.group == "land") & (oac["var"] == "compound")]
RECS = [("ERA5 [0.25]", "ERA5", "ERA5", "ERA5"), ("CRU-P [0.25]", "CRU-P", "CRU-P", "CRU-P"),
        ("CRU-full [0.25]", "CRU-full", "CRU-full", "CRU-full"), ("GPCC-P [0.25]", "GPCC-P", "GPCC-P", "GPCC-P"),
        ("ERA5-pev [0.25]", "ERA5-pev", "ERA5-pev", None)]
SHAPE = {"linear": "straight line", "quadratic": "quadratic", "cubic": "cubic", "hinge": "hinge", "step": "step",
         "step+trend": "step + trend"}
assert b7.w_linear.max() < 0.01                                   # caption: straight line weight < 0.01 everywhere
rows = []
for key, lab, a1, a2 in RECS:
    r = b7.loc[key]
    assert r.p_post1979 < 0.001
    rows.append(f"{lab} & {r.years.replace('-', '--')} & {SHAPE[r.best]} & {f(r.tr_pre1979, 3)}{dag(r.p_pre1979)} & "
                f"{f(r.tr_post1979, 3)} & {fp(acc1.loc[a1, 'p_supF'])} & {fp(acc2.loc[a2, 'p_supF']) if a2 else '--'} \\\\")
r = acc2.loc["CHIRPS-P"]
rows.append(f"CHIRPS-P & 1983--2020 & \\multicolumn{{3}}{{c}}{{(record starts in 1981)}} & -- & {fp(r.p_supF)} \\\\")
for key, (h, d), lab in [("ERA5xERA5 [1deg W1]", ("ERA5", "ERA5"), "1$^\\circ$ ERA5 $\\times$ ERA5"),
                         ("BerkeleyxERA5 [1deg W1]", ("Berkeley", "ERA5"), "1$^\\circ$ Berkeley $\\times$ ERA5"),
                         ("ERA5xCRU [1deg W1]", ("ERA5", "CRU"), "1$^\\circ$ ERA5 $\\times$ CRU"),
                         ("BerkeleyxCRU [1deg W1]", ("Berkeley", "CRU"), "1$^\\circ$ Berkeley $\\times$ CRU"),
                         ("ERA5xGPCC+CRU-PET [1deg W1]", ("ERA5", "GPCC+CRU-PET"), "1$^\\circ$ ERA5 $\\times$ GPCC/CRU-$PET$"),
                         ("BerkeleyxGPCC+CRU-PET [1deg W1]", ("Berkeley", "GPCC+CRU-PET"), "1$^\\circ$ Berkeley $\\times$ GPCC/CRU-$PET$")]:
    r = b7.loc[key]
    assert r.p_post1979 < 0.001
    pa = oac[(oac.heat == h) & (oac.drought == d)].p_supF.iloc[0]
    rows.append(f"{lab} & {r.years.replace('-', '--')} & {SHAPE[r.best]} & {f(r.tr_pre1979, 3)}{dag(r.p_pre1979)} & "
                f"{f(r.tr_post1979, 3)} & {fp(pa)} & -- \\\\")
_sig = [k for k, *_ in RECS if acc1.loc[k.split(" ")[0], "p_supF"] < 0.05] + [f"{r.heat}x{r.drought}" for r in oac.itertuples() if r.p_supF < 0.05]
print("sup-F p < 0.05 within 1979-2020:", _sig, "| within 1983-2020:", acc2.index[acc2.p_supF < 0.05].tolist())
assert set(_sig) == {"ERA5 [0.25]", "ERA5xERA5"} and not (acc2.p_supF < 0.05).any()         # caption: only the two ERA5 records
T["tab:shape"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Shape of the land-mean compound record and tests for a change of rate.}\revtag{R1.4a--e, R1.6} Columns give,
for each record, the best-fitting of six shapes of the annual land-mean series by the Bayesian information criterion.
The shapes are a straight line, quadratic, cubic, continuous hinge with one change of slope, step, and step plus trend, each
with first-order autoregressive errors. The straight line has a weight below 0.01 in every record. Columns also give the
least-squares trend before 1979 and from 1979 to the end of the record (event-months\,decade$^{-1}$; every post-1979 trend has
$p<0.001$). The last columns give the $p$-value of the sup-$F$ test for a change of slope within 1979--2020 and within
1983--2020. The test uses a simulated null with the series' own autocorrelation. Records that use ERA5 evaporative demand are
best fitted by a smooth curvature with a slight pre-1979 decline. Records with station-based evaporative demand (CRU) show
no trend before the late 1970s and a rise since. A change of rate after 1979 is
significant only in the two ERA5 records over 1979--2020, and in no record over 1983--2020. $^{\dagger}$: $p\ge0.05$.}
\label{tab:shape}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lllcccc}
\toprule
 & & & \multicolumn{2}{c}{Trend} & \multicolumn{2}{c}{sup-$F$ $p$} \\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}
Record & Years & Best shape (BIC) & Before 1979 & From 1979 & 1979--2020 & 1983--2020 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:africa
tam = w2[(w2.cells == "tamsat") & (w2.key == "actual")]
UN = [("land", "Africa (TAMSAT cells)"), ("drylands", "Drylands"), ("humid", "Humid"), ("SAH", "Sahara"),
      ("WAF", "Western Africa"), ("CAF", "Central Africa"), ("NEAF", "N.\\ Eastern Africa"), ("SEAF", "S.\\ Eastern Africa")]
DS = ["ERA5", "CHIRPS-P", "TAMSAT-P", "GPCC-P", "CRU-P", "CRU-full"]
rows = []
for var, vlab in (("compound", "Compound"), ("drought", "Drought")):
    rows.append(f"\\addlinespace\n\\multicolumn{{7}}{{l}}{{\\emph{{{vlab} months: least-squares trend 1983--2020 (months\\,decade$^{{-1}}$)}}}}\\\\")
    for g, lab in UN:
        s = tam[(tam.group == g) & (tam["var"] == var)].set_index("data")
        if not len(s):
            continue
        rows.append(f"{lab} & " + " & ".join(f"{f(s.loc[k, 'tr_full'], 2)}{dag(s.loc[k, 'p_full'])}" for k in DS) + " \\\\")
cr = pd.read_csv(DR / "africa/cpc_heat_check.csv").set_index("unit")
heat_rows = []
for u in cr.index:
    rr = cr.loc[u]
    heat_rows.append(f"{u.replace('Africa (kept cells)', 'Africa')} & {f(rr.ERA5_tr, 2)}{dag(rr.ERA5_p)} & {f(rr.Berkeley_tr, 2)}{dag(rr.Berkeley_p)} & {f(rr.CPC_tr, 2)}{dag(rr.CPC_p)} & {rr.r_e5_cpc:.2f} \\\\")
sup = pd.read_csv(DR / "gauge_support/support_by_region.csv").set_index("group")
sup_rows = []
for g in ["land", "hyper-arid", "SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF"]:
    if g in sup.index:
        q = sup.loc[g]
        sup_rows.append(f"{g if g not in ('land', 'hyper-arid') else g.capitalize()} & {q.CRU_1980s:.2f} & {q.CRU_2010s:.2f} & {q.GPCC_1980s:.2f} & {q.GPCC_2010s:.2f} \\\\")
# Technical check 2026-12-21: no multi-part tables. The former parts a, b and c are three tables (africa, africaheat,
# africastations), kept in one AUTO block.
T["tab:africa"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Africa: compound and drought months with every precipitation data set.}\revtag{R1.3b, R1.6} Least-squares
trend over 1983--2020 of compound and drought months on the """ + NC[3] + r""" cells covered by TAMSAT, with each precipitation data
set. All use ERA5 $PET$ except CRU-full, which uses CRU~TS $PET$; $^{\dagger}$: $p\ge0.05$. In the drylands the increase
holds in every data set. In humid Central and East Africa, ERA5's heat and drought trends exceed the station-based estimates
(this table and Supplementary Table~\ref{tab:africaheat}), whose station support and variability decline after 2000 (Supplementary
Table~\ref{tab:africastations}).}
\label{tab:africa}
\begin{tabular}{lcccccc}
\toprule
Unit & ERA5 & CHIRPS & TAMSAT & GPCC & CRU-P & CRU-full \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Africa: heatwave months against station-based temperature.}\revtag{R1.3b, R1.6} Heatwave-month trend over
1979--2023 (months\,decade$^{-1}$) from ERA5, Berkeley Earth, and the CPC station-based analysis on common $1^\circ$ cells and
days. Each uses its own 1981--2010 $T_{90}$; the last column gives the correlation of ERA5 with CPC. Region abbreviations as
in Supplementary Table~\ref{tab:full}; $^{\dagger}$: $p\ge0.05$.}
\label{tab:africaheat}
\begin{tabular}{lcccc}
\toprule
Unit & ERA5 & Berkeley & CPC & $r$(ERA5, CPC) \\
\midrule
""" + "\n".join(heat_rows) + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Station support of the gauge-based precipitation analyses over Africa.}\revtag{R1.3b, R1.6} Share of months
with at least one contributing station (CRU~TS, $0.5^\circ$ cell) or gauge (GPCC, $1^\circ$ block) in the 1980s and 2010s,
for all land, hyper-arid land, and the African AR6 regions (abbreviations as in Supplementary Table~\ref{tab:full}).}
\label{tab:africastations}
\begin{tabular}{lcccc}
\toprule
 & \multicolumn{2}{c}{CRU~TS} & \multicolumn{2}{c}{GPCC} \\
Unit & 1980s & 2010s & 1980s & 2010s \\
\midrule
""" + "\n".join(sup_rows) + r"""
\bottomrule
\end{tabular}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:attribution
cf = pd.read_csv(DR / "counterfactual_v2/detrended_cf_cubic.csv")
G = ["hyper-arid", "arid", "semi-arid", "dry sub-humid", "drylands", "humid", "land"]
GL = {"hyper-arid": "Hyper-arid", "arid": "Arid", "semi-arid": "Semi-arid", "dry sub-humid": "Dry sub-humid",
      "drylands": "Drylands", "humid": "Humid", "land": "Land"}
DSN = ["ERA5", "CRU-P", "CRU-full", "GPCC-P", "CHIRPS-P", "ERA5-pev"]
_j = cf[cf.group.isin(G) & cf.data.isin(DSN)].copy(); _j["j"] = 100 * (_j.joint_change / _j.actual_change).abs()
_big = _j[(_j.j > 10.5)][["data", "group", "var", "actual_change", "j"]]; JMAX = _j[_j.j <= 10.5].j.max()       # exceptions are named in the caption
assert set(zip(_big.data, _big.group)) == {("ERA5-pev", "hyper-arid"), ("CRU-full", "humid")}, _big
JPEV, JCRU = _big[_big.data == "ERA5-pev"].j.max(), _big[_big.data == "CRU-full"].iloc[0]; assert JCRU["var"] == "drought"
JTXT = (f"{JMAX:.0f}\\% of the change ({JPEV:.0f}\\% with ERA5 potential evaporation in hyper-arid land, and {JCRU.j:.0f}\\% of the small "
        f"humid-land drought change of {JCRU.actual_change:.2f} months\\,yr$^{{-1}}$ with CRU-full).")
rows = []
for var, vlab in (("drought", "Drought months: change, and shares (\\%) carried by the change in $PET$ / in $P$"),
                  ("compound", "Compound months: change, and shares (\\%) carried by $PET$ / $P$ / heatwave months")):
    rows.append(f"\\addlinespace\n\\multicolumn{{7}}{{l}}{{\\emph{{{vlab}}}}}\\\\")
    for g in G:
        cells = []
        for d in DSN:
            r = cf[(cf.data == d) & (cf.group == g) & (cf["var"] == var)]
            if not len(r):
                cells.append("--"); continue
            r = r.iloc[0]; a = r.actual_change
            pet, p = 100 * r.PETcontrib_change / a, 100 * r.Pcontrib_change / a
            pet, p = (0.0 if abs(v) < 0.5 else v for v in (pet, p))                      # print 0, not -0
            if var == "drought":
                cells.append(f"{a:.2f}: {pet:.0f} / {p:.0f}".replace("-", "$-$"))
            else:
                heat = 100 * (a - r.bothcontrib_change) / a
                cells.append(f"{a:.2f}: {pet:.0f} / {p:.0f} / {heat:.0f}".replace("-", "$-$"))
        rows.append(f"{GL[g]} & " + " & ".join(cells) + " \\\\")
T["tab:attribution"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Parts of the change in drought and compound months carried by the change in evaporative demand, in
precipitation, and in heatwave months.}\revtag{R2.1, R3.3} SPEI-1 is recomputed with the long-term (cubic) change of $PET$,
of $P$, or of both removed per cell and calendar month (Methods). Year-to-year variability is kept, and the fitted
distribution of the actual water balance is reused. Each cell gives the change in months\,yr$^{-1}$ and the share of it
removed with each component's change. Changes are from 1950--1979 to 1996--2025 (GPCC to 1991--2020; CHIRPS from 1981--2002
to 2003--2025). For compound months the heat share is the change that remains with both components detrended. The joint remainder is at
most """ + JTXT + r""" In hyper-arid land precipitation is
near zero, so its share there is small by construction; the shares are statistical contributions, not a causal
partition. In CRU-P, GPCC-P, and CHIRPS-P, $PET$ is ERA5's; CRU-full and ERA5-pev change $PET$.}
\label{tab:attribution}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Class & ERA5 & CRU-P & CRU-full & GPCC-P & CHIRPS-P & ERA5-pev \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:et0drivers
et = pd.read_csv(DR / "et0_drivers/et0_driver_trends.csv").set_index("unit")
EU = [("hyper-arid", "Hyper-arid"), ("arid", "Arid"), ("semi-arid", "Semi-arid"), ("dry sub-humid", "Dry sub-humid"),
      ("humid", "Humid"), ("land", "Land"), ("SAH", "Sahara"), ("MED", "Mediterranean"), ("CAF", "Central Africa"),
      ("SAS", "South Asia")]
rows = []
for u, lab in EU:
    if u not in et.index:
        continue
    r = et.loc[u]
    assert r.et0_tr79_p < 0.001, u                                   # caption: every trend p < 0.001
    rows.append(f"{lab} & {r.et0_mean:,.0f} & {f(r.et0_tr79, 1, True)} & " + " & ".join(
        f(r[f"contrib79_lf_{k}"], 1, True) for k in ("temperature", "longwave", "humidity", "shortwave", "wind")) + " \\\\")
hc = pd.read_csv(DR / "south_asia/hadisdh_compare_units.csv")
hs = pd.read_csv(DR / "south_asia/hadisdh_scaled_units.csv")
hrows = []
for u, lab in [("land", "Land"), ("hyper-arid", "Hyper-arid"), ("arid", "Arid"), ("semi-arid", "Semi-arid"),
               ("drylands", "Drylands"), ("humid", "Humid"), ("SAH", "Sahara"), ("MED", "Mediterranean"), ("SAS", "South Asia")]:
    s = hc[(hc.unit == u) & (hc["var"] == "e")].set_index("data")
    if not len(s):
        continue
    dd = s.loc["ERA5 - HadISDH"]
    cs = hs[(hs.unit == u) & (hs["var"] == "compound")].set_index("case")
    e5 = cs.loc["ERA5 (f=1)", "change"] if "ERA5 (f=1)" in cs.index else np.nan
    st = cs.loc["HadISDH"] if "HadISDH" in cs.index else None
    stc = f"{f(st.change, 2, True)}" if st is not None else "--"
    hrows.append(f"{lab} & {int(s.loc['HadISDH', 'n_boxes'])} & {f(s.loc['HadISDH', 'tr'], 3)} & {f(s.loc['ERA5', 'tr'], 3)} & "
                 f"{f(s.loc['CRU', 'tr'], 3)} & {f(dd.tr, 3, True)} & {fp(dd.p)} & {f(e5, 2, True)} & {stc} \\\\")
T["tab:et0drivers"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{What changed evaporative demand.}\revtag{R3.3, R3.4, R2.8} Mean annual FAO-56 $ET_0$ (mm\,yr$^{-1}$,
1950--2025) and its least-squares trend over 1979--2025 (mm\,yr$^{-1}$\,decade$^{-1}$; every trend has $p<0.001$).
Contribution of each input group: from $ET_0$ recomputed with that group's low-frequency change removed (Methods;
$0.5^\circ$ land subsample). Temperature acts through the saturation deficit, the slope of the saturation curve, and
outgoing longwave radiation. Downward longwave radiation rises with a warmer and moister atmosphere. ERA5's humidity trends
are compared with homogenised stations in Supplementary Table~\ref{tab:humidity}.}
\label{tab:et0drivers}
\begin{tabular}{lccccccc}
\toprule
Unit & $ET_0$ & Trend & Temperature & Downward longwave & Humidity & Shortwave & Wind \\
\midrule
""" + "\n".join(rows).replace(",", "{,}") + r"""
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{ERA5's humidity trends compared with homogenised stations.}\revtag{R3.3, R3.4, R2.8} Vapour-pressure trend
over 1979--2024 (hPa\,decade$^{-1}$) from HadISDH.land, ERA5, and CRU~TS on identical $5^\circ$ boxes and months. Also given
are the ERA5 minus HadISDH trend and its $p$. Compound change (1950--1979 to 1996--2025, event-months\,yr$^{-1}$): from
ERA5 and with ERA5's humidity change rescaled to the station-observed rate (Methods).}
\label{tab:humidity}
\begin{tabular}{lcccccccc}
\toprule
 & & \multicolumn{3}{c}{Vapour-pressure trend} & \multicolumn{2}{c}{ERA5 $-$ HadISDH} & \multicolumn{2}{c}{Compound change} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Unit & Boxes & HadISDH & ERA5 & CRU & Trend & $p$ & ERA5 & Station rate \\
\midrule
""" + "\n".join(hrows) + r"""
\bottomrule
\end{tabular}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:modes
pc = pd.read_csv(DR / "modes/pixel_corr_fdr.csv")
ag = pd.read_csv(DR / "modes/aggregate_corr.csv")
lk = pd.read_csv(DR / "modes/trend_leakage.csv").set_index("group")
ld = pd.read_csv(DR / "modes/lead_corr.csv")
MODES = ["ENSO", "IOD", "NAO", "PDO", "AMO", "SAM"]
rows = []
for m in MODES:
    s = pc[(pc["mode"] == m) & (pc.season.isin(["ANN", "DJF", "MAM", "JJA", "SON"]))].set_index("season")
    best = s.land_share_fdr_sig.idxmax()
    cells = [f"{100 * s.loc[k, 'land_share_fdr_sig']:.1f}" if k in s.index else "--" for k in ["ANN", "DJF", "MAM", "JJA", "SON"]]
    sea = {"ENSO": "DJF", "IOD": "SON"}.get(m, "ANN")
    a = ag[(ag["mode"] == m) & (ag.season == sea)].set_index("group")
    rr = [f"{f(a.loc[g, 'r'], 2)}{dag(a.loc[g, 'p_eff'])}" if g in a.index else "--" for g in ["land", "drylands", "humid"]]
    leak = lk.loc["land", f"leak79_{m}"] if f"leak79_{m}" in lk.columns else np.nan
    rows.append(f"{m} & " + " & ".join(cells) + f" & {sea} & " + " & ".join(rr) + f" & {f(leak, 3, True) if np.isfinite(leak) else '--'} \\\\")
L = lk.loc["land"]
lead = ld[(ld["mode"] == "ENSO") & (ld.predictor == "SON(y-1)") & (ld.group == "land")].set_index("target")
T["tab:modes"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Association of compound months with six modes of climate variability.}\revtag{R2.3, R2.7, R2.9, R3.5} Every index and
compound series is the anomaly from its centred 21-year running mean (Methods). Footprint: share of land (\%) with a
significant per-pixel correlation between the seasonal index and same-season compound anomalies (false-discovery rate
10\%). By chance, at most about 1\% of land would be expected. $r$: correlation of the index with land,
dryland, and humid-land anomalies in the season shown ($p$ from effective sample sizes; $^{\dagger}$: $p\ge0.05$). Trend leakage: change in the
1979--2022 land-mean trend (event-months\,decade$^{-1}$) attributed to each mode. It comes from a joint regression of the
anomalies on the five indices available from 1951 (SAM, from 1979, is excluded). Together they lower the trend from """ + f"{L.trend79_raw:.2f} to {L.trend79_modes_removed:.2f}" + r""",
mostly through the AMO. Because the AMO index retains part of the forced warming, this bounds their role from above. The
preceding September--November ENSO index correlates with land compound anomalies at $r=""" + f"{lead.loc['DJF', 'r']:.2f}" + r"""$ in
December--February and $r=""" + f"{lead.loc['MAM', 'r']:.2f}" + r"""$ in March--May. Because the anomalies are taken from a centred
running mean, this is an association, not forecast skill. SAM is available from 1979 and AMO to 2022.}
\label{tab:modes}
\begin{tabular}{lccccccccccc}
\toprule
 & \multicolumn{5}{c}{Footprint (\% of land)} & \multicolumn{4}{c}{$r$, same-season anomalies} & \\
\cmidrule(lr){2-6}\cmidrule(lr){7-10}
Mode & Annual & DJF & MAM & JJA & SON & Season & Land & Drylands & Humid & Trend leakage \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:exposure
de = pd.read_csv(DR / "exposure/decomposition_by_unit.csv")
es = pd.read_csv(DR / "exposure/exposure_summary.csv")
iv = pd.read_csv(DR / "exposure/isimip_vs_hyde.csv")
full = de[(de.run == "era5_1950_2025")].set_index("unit")
since = de[(de.run == "era5_1981_2025_chirpsmask")]
since = since.set_index("unit") if len(since) else None
U = [("global", "Land"), ("hyper-arid", "Hyper-arid"), ("drylands", "Drylands"), ("humid", "Humid"), ("Africa", "Africa"),
     ("AR6:EAS", "East Asia"), ("AR6:SAS", "South Asia")]
rows = []
for u, lab in U:
    r = full.loc[u]
    s81 = since.loc[u] if since is not None and u in since.index else None
    rows.append(f"{lab} & {100 * r.pop_share_late:.1f} & {100 * r.dE_share_of_global:.1f} & {r.pop_growth_x:.1f} & "
                f"{f(r.perperson_change_pct, 0, True)}\\% & {f(r.hazard_change_fixedpop_pct, 0, True)}\\% & "
                f"{f(100 * r.hazard, 0)} / {f(100 * r.population, 0)} / {f(100 * r.interaction, 0)} & {f(100 * r.hazard_sym, 0)} / {f(100 * r.population_sym, 0)} & "
                f"{f(100 * s81.hazard_sym, 0) if s81 is not None else '--'} \\\\")
LAYER = es[es.exp == "era5_1950_2025"].set_index("pop")
lay = "; ".join(f"{n} {LAYER.loc[k, 'f_pct']:+.0f}\\%" for k, n in [("hyde_dynamic", "HYDE~3.5 annual"), ("hyde_2025", "HYDE~3.5 fixed at 2025"),
                                                                   ("landscan_2024", "LandScan 2024 fixed")] if k in LAYER.index)
isi = iv[(iv.exp == "era5_1950_2025") & (iv["pop"] == "ISIMIP3a")].f_pct.iloc[0]
w1p = pd.read_csv(DR / "paper_numbers/S2_units_across_W1.csv")
w1p = w1p[(w1p.kind == "person-weighted") & (w1p.unit == "land") & (w1p["var"] == "compound")].set_index("data")
haz = "; ".join(f"{k} {w1p.loc[k, 'pct']:+.0f}\\%" for k in ["ERA5", "CRU-P", "CRU-full", "GPCC-P", "ERA5-pev"])
T["tab:exposure"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Exposure of people to compound months, 1950--1979 to 1996--2025.}\revtag{R1.1, R3.1, R3.2} Columns give the
population share (1996--2025 mean, HYDE~3.5) and the share of the global rise in total exposure (person-months\,yr$^{-1}$).
They also give the population growth factor and the change in per-person (population-weighted) compound frequency.
Hazard change: change in compound frequency at fixed 1950--1979 population. The rise in total exposure is split into
hazard, population, and interaction terms (\%) and into symmetric hazard and population parts (\%). The last column gives
the symmetric hazard share between 1981--1995 and 2011--2025 ($60^\circ$S--$60^\circ$N).
Africa: the eight African AR6 regions (Mediterranean North Africa is in MED). Per-person change on land with other
population layers: """ + lay + f"; ISIMIP3a {isi:+.0f}\\%" + r""". With each hazard data set (1951--1980 to 1991--2020): """ + haz + r""".
These are exposure measures; vulnerability and impacts are not assessed.}
\label{tab:exposure}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
Unit & Population (\%) & Share of rise (\%) & Population growth ($\times$) & Per-person change & Hazard, fixed population &
Hazard / population / interaction & Symmetric hazard / population & Symmetric hazard, 1981--2025 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- tab:sampling (sampling/sampling_full_grid.py, every land cell)
sc = pd.read_csv(DR / "text_checks/sampling_full_units.csv").set_index(["unit", "var", "data"])
sg = pd.read_csv(DR / "text_checks/sampling_full_agreement.csv"); sg = sg[(sg["var"] == "compound") & (sg.against == "24h")].set_index("unit")
rows = []
for c, lab in [("hyper-arid", "Hyper-arid"), ("arid", "Arid"), ("semi-arid", "Semi-arid"), ("dry sub-humid", "Dry sub-humid"),
               ("humid", "Humid"), ("drylands", "Drylands"), ("land", "Land")]:
    if c == "drylands":
        rows.append("\\midrule")
    for v in ("compound", "heat", "drought"):
        assert all(sc.loc[(c, v, k), "p"] < 0.05 for k in ("6h", "24hd", "24h")), (c, v)          # caption: every change significant
    rows.append(f"{lab} & " + " & ".join(f"{sc.loc[(c, v, k), 'change']:.2f}" for v, ks in (("compound", ("6h", "24hd", "24h")), ("heat", ("6h", "24h")),
                ("drought", ("6h", "24hd", "24h"))) for k in ks) + " \\\\")
T["tab:sampling"] = r"""\begin{revblock}
\begin{table}[htbp]
\centering
\footnotesize
\caption{\textbf{Changes with four and with 24 hourly values a day.}\revtag{R1.6} Change between the 1950--1979 and 1996--2025 means
(months\,yr$^{-1}$) of the area-weighted annual series, on every land cell of the record (Supplementary Note~2). 4~h: the four
synoptic hours 00/06/12/18~UTC with $ET_0$ computed daily. 24~h, daily: all 24 hourly values with $ET_0$ computed daily. 24~h: this study
(all 24 hourly values and the monthly $ET_0$ step of Methods). Heatwave months do not depend on $ET_0$. Every change is
significant ($p<0.05$).}
\label{tab:sampling}
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{3}{c}{Compound} & \multicolumn{2}{c}{Heatwave} & \multicolumn{3}{c}{Drought} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-9}
Class & 4~h & 24~h, daily & 24~h & 4~h & 24~h & 4~h & 24~h, daily & 24~h \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
\end{revblock}"""

# ---------------------------------------------------------------- splice
SI.mkdir(parents=True, exist_ok=True)
for lab, body in T.items():          # one LaTeX file per table (revblock = the revision's change mark-up)
    body = body.replace("\\begin{revblock}", "").replace("\\end{revblock}", "")
    body = re.sub(r"\\revtag\{[^}]*\}", "", body).strip()      # reviewer-comment tags of the mark-up
    (SI / (lab.replace("tab:", "") + ".tex")).write_text(body + "\n")
print("wrote", len(T), "tables to", SI)
