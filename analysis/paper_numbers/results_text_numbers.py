"""Every number quoted in the rewritten Results (2026-11-16), read from the analysis CSVs, plus three numbers that the
metric policy needed but no earlier script computed:
  (a) where the FDR-significant per-pixel DECREASES lie (AR6 shares of the decrease area);
  (b) whether "the hotspots have moved" (early vs late regional means uncorrelated) holds in every W1 data set;
  (c) regional compound CHANGE vs drought / heat CHANGE correlations and Steiger's Z (the submitted version used
      full-record Theil-Sen trends), and compound change vs log aridity across the 44 regions.
Output: analysis_data/paper_numbers/results_text_numbers.txt (also printed).
Run from the repo root: python3 analysis/paper_numbers/results_text_numbers.py"""
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, norm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from chd import regions

DR = ROOT / "analysis_data"
S1 = pd.read_csv(DR / "paper_numbers/S1_units_era5.csv")
S2 = pd.read_csv(DR / "paper_numbers/S2_units_across_W1.csv")
S2s = pd.read_csv(DR / "paper_numbers/S2_units_across_W1_summary.csv")
pd.set_option("display.width", 250, "display.float_format", "{:.3f}".format, "display.max_rows", 200)


def g(kind, unit, var, col):
    r = S1[(S1.kind == kind) & (S1.unit == unit) & (S1["var"] == var)]
    assert len(r) == 1, (kind, unit, var); return r[col].iloc[0]


def steiger(c, d, h):
    r_cd, r_ch, r_hd = pearsonr(c, d)[0], pearsonr(c, h)[0], pearsonr(h, d)[0]; n = len(c)
    rm2 = (r_cd ** 2 + r_ch ** 2) / 2; f = min((1 - r_hd) / (2 * (1 - rm2)), 1.0); hh = (1 - f * rm2) / (1 - rm2)
    Z = (np.arctanh(r_cd) - np.arctanh(r_ch)) * np.sqrt((n - 3) / (2 * (1 - r_hd) * hh))
    return r_cd, r_ch, r_hd, Z, 2 * norm.sf(abs(Z))


buf = io.StringIO()
with redirect_stdout(buf):
    cols = ["early", "late", "change", "change_lo", "change_hi", "pct", "p_change", "tr79", "tr79_lo", "tr79_hi", "p79",
            "ts79_ref", "trpre", "p_pre"]
    print("== 1. ERA5 land and aridity classes (S1) ==")
    print(S1[(S1.kind.isin(["aggregate", "aridity"]))][["unit", "var"] + cols].to_string(index=False))
    print("\n== 2. person- and cropland-weighted (S1) ==")
    print(S1[S1.kind.isin(["person-weighted", "cropland-weighted"])][["kind", "unit", "var", "early", "late", "change", "change_lo",
                                                                        "change_hi", "pct", "p_change", "tr79", "p79"]].to_string(index=False))
    # ---- AR6 -----------------------------------------------------------------------------------------------------
    ar = S1[(S1.kind == "AR6")].pivot(index="unit", columns="var", values=["change", "p_change", "early", "late", "tr79", "p79", "pct"])
    c = ar[("change", "compound")]; pc = ar[("p_change", "compound")]
    print(f"\n== 3. AR6 compound change: sig. increase p<0.05 {((c > 0) & (pc < 0.05)).sum()} / {len(c)}, p<0.01 {((c > 0) & (pc < 0.01)).sum()}; "
          f"negative change {int((c < 0).sum())}; min {c.idxmin()} {c.min():.2f} (p={pc[c.idxmin()]:.2f})")
    print("not significant:", ", ".join(f"{u} {c[u]:+.2f} (p={pc[u]:.2f})" for u in c.index[pc >= 0.05]))
    top = c.sort_values(ascending=False)
    print("top 12 by change:", ", ".join(f"{u} {top[u]:.2f}" for u in top.index[:12]))
    hiE = ar[("early", "compound")]; hiL = ar[("late", "compound")]
    print(f"top-10 early means {hiE[top.index[:10]].min():.2f}-{hiE[top.index[:10]].max():.2f}; late {hiL[top.index[:10]].min():.2f}-{hiL[top.index[:10]].max():.2f}")
    print("late > early in", int((hiL > hiE).sum()), "of", len(hiL), "; exceptions:", list(hiL.index[hiL <= hiE]))
    tab = regions.ar6_region_table()
    afr = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
    print("African/Malagasy among top 10:", sum(u in afr for u in top.index[:10]))
    # (b) hotspots moved, every data set
    print("\n== 4. (b) early vs late regional compound means across the 44 regions ==")
    print(f"ERA5 1950-79 vs 1996-2025: r = {pearsonr(hiE, hiL)[0]:.2f}")
    for ds, s in S2[(S2.kind == "AR6") & (S2["var"] == "compound")].groupby("data"):
        print(f"  W1 {ds:9s} 1951-80 vs 1991-2020: r = {pearsonr(s.early, s.late)[0]:+.2f} (p={pearsonr(s.early, s.late)[1]:.2f}), n={len(s)}")
    # (c) regional change correlations + aridity
    rs = pd.read_csv(ROOT / "figures/manuscript/tables/regional_stats.csv")
    key = "region" if "region" in rs.columns else rs.columns[0]
    ai = rs.set_index(key)["area_weighted_log_mean_ai"] if "area_weighted_log_mean_ai" in rs.columns else None
    cc, dd_, hh_ = ar[("change", "compound")], ar[("change", "drought")], ar[("change", "heat")]
    r_cd, r_ch, r_hd, Z, p = steiger(cc.values, dd_.values, hh_.values)
    print(f"\n== 5. (c) regional period changes: r(compound, drought) = {r_cd:.2f}, r(compound, heat) = {r_ch:.2f}, "
          f"r(heat, drought) = {r_hd:.2f}; Steiger Z = {Z:.2f}, p = {p:.2g}; n = {len(cc)}")
    print(f"   heat change range {hh_.min():.2f} to {hh_.max():.2f} (all > 0: {bool((hh_ > 0).all())}); drought change range {dd_.min():.2f} ({dd_.idxmin()}) to {dd_.max():.2f} ({dd_.idxmax()})")
    if ai is not None:
        abbr = dict(zip(tab.name, tab.abbrev)); ai2 = ai.rename(index=lambda x: abbr.get(x, x)).reindex(cc.index)
        ok = ai2.notna()
        print(f"   r(compound change, log AI) = {pearsonr(cc[ok], np.log(ai2[ok]))[0]:.2f} (n={ok.sum()})")
    # (a) decrease location
    Z_ = np.load(DR / "pixel_significance/pixel_tests_era5.npz"); E = np.load(DR / "paper_numbers/land_cells_1950_2025.npz")  # compact copy (land_cells.py)
    assert (Z_["cell"] == E["cell"]).all()
    lat = E["lat"][E["cell"] // 1440]; w = np.cos(np.deg2rad(lat)); ab = dict(zip(tab.region_index, tab.abbrev))
    dec = Z_["compound_1950-2025_sigfdr"] & (Z_["compound_1950-2025_z"] < 0)
    inc = Z_["compound_1950-2025_sigfdr"] & (Z_["compound_1950-2025_z"] > 0)
    print(f"\n== 6. (a) per-pixel AR(1)+FDR: increase {100 * w[inc].sum() / w.sum():.1f}% of land, decrease {100 * w[dec].sum() / w.sum():.2f}%")
    sh = pd.Series(w[dec], index=E["ar6"][dec]).groupby(level=0).sum() / w[dec].sum()
    print("   decrease area by AR6 region:", ", ".join(f"{ab.get(int(k), k)} {100 * v:.0f}%" for k, v in sh.sort_values(ascending=False).head(6).items()))
    ls = pd.read_csv(DR / "pixel_significance/land_shares.csv")
    print(ls[ls["var"].isin(["compound", "heat", "drought"]) & (ls.window == "1950-2025")][["var", "group", "ar1fdr_inc", "ar1fdr_dec", "p_crit_fdr", "change_pos"]].to_string(index=False))
    # ---- deserts ----
    print("\n== 7. deserts (S1) ==")
    dz = S1[(S1.kind == "desert") & (S1["var"] == "compound")][["unit", "early", "late", "change", "change_lo", "change_hi", "p_change", "tr79", "p79"]]
    print(dz.sort_values("change", ascending=False).to_string(index=False))
    print("sig. increase:", int(((dz.change > 0) & (dz.p_change < 0.05)).sum()), "; sig. decrease:", list(dz.unit[(dz.change < 0) & (dz.p_change < 0.05)]))
    sd = S2s[(S2s.kind == "desert") & (S2s["var"] == "compound")]
    print("deserts significant in all 5 W1 data sets:", list(sd.unit[sd.n_sig_increase_change == 5]), "; 4 of 5:", list(sd.unit[sd.n_sig_increase_change == 4]))
    sa = S2s[(S2s.kind == "AR6") & (S2s["var"] == "compound")]
    print("AR6 significant in all 5:", int((sa.n_sig_increase_change == 5).sum()), "; >=4:", int((sa.n_sig_increase_change >= 4).sum()))
    # ---- aridity, across data sets (W1) ----
    print("\n== 8. W1 cross-data-set summary (S2) ==")
    print(S2s[S2s.kind.isin(["aggregate", "aridity", "person-weighted"])][["kind", "unit", "var", "n_data", "n_sig_increase_change", "pct_min", "pct_max", "tr79_min", "tr79_max", "era5_pct"]].to_string(index=False))
    # ---- N attribution ----
    n = pd.read_csv(DR / "counterfactual_v2/detrended_cf_cubic.csv")
    n = n[n.periods != "1981-2002 vs 2003-2025"]
    print("\n== 9. N: share of the change carried by the PET change / P change / heat (compound) ==")
    for var in ("drought", "compound"):
        x = n[n["var"] == var].copy()
        x["PET%"] = 100 * x.PETcontrib_change / x.actual_change; x["P%"] = 100 * x.Pcontrib_change / x.actual_change
        x["heat%"] = 100 * x.both_detr_change / x.actual_change
        x["joint%"] = 100 * x.joint_change / x.actual_change
        print(var); print(x[x.group.isin(["hyper-arid", "arid", "semi-arid", "drylands", "humid", "land"])].pivot(index="group", columns="data", values=["PET%", "P%"] + (["heat%"] if var == "compound" else []) + ["joint%"]).round(0).to_string())
    # ---- O ET0 drivers ----
    o = pd.read_csv(DR / "et0_drivers/et0_driver_trends.csv").set_index("unit")
    print("\n== 10. O: ET0 trend 1979-2025 (mm/yr per decade) and driver contributions ==")
    print(o[["et0_mean", "et0_tr79", "et0_tr79_p"] + [c_ for c_ in o.columns if c_.startswith("contrib79_lf_")]].round(1).to_string())
    od = pd.read_csv(DR / "et0_drivers/drought_driver_trends.csv")
    hy = od[od.unit == "hyper-arid"].set_index("variant")
    print("hyper-arid compound change actual", round(hy.loc["actual", "compound_change"], 2), "; with all PET drivers' change removed:",
          round(hy.loc["lf_all", "compound_change"], 2), f"-> PET carries {100 * hy.loc['lf_all', 'compound_change_contrib'] / hy.loc['actual', 'compound_change']:.0f}%")
    pv = pd.read_csv(DR / "pet_choice/pet_by_class.csv")
    print(pv[(pv.source.str.contains("ERA5 e|actual", case=False, regex=True)) | (pv.source == "ERA5_e")][["group", "source", "trend_full_pct_dec", "trend_1979_pct_dec"]].to_string(index=False))
    print(pv.source.unique())
    # ---- D exposure ----
    D = pd.read_csv(DR / "exposure/decomposition_by_unit.csv")
    d0 = D[(D.run == "era5_1950_2025") & (D.periods == "1950-1979 vs 1996-2025")]
    print("\n== 11. D: exposure decomposition, ERA5 1950-79 vs 1996-2025 (HYDE dynamic) ==")
    print(d0[d0.unit.isin(["global", "hyper-arid", "drylands", "humid (AI>=0.65)", "Africa", "Africa drylands", "Africa humid", "AR6:EAS", "AR6:SAS"])][
        ["unit", "pop_share_late", "pop_growth_x", "dE_share_of_global", "E_early_M", "E_late_M", "hazard", "population", "interaction", "hazard_sym",
         "population_sym", "hazard_change_fixedpop_pct", "perperson_change_pct", "perperson_ts79"]].to_string(index=False))
    d1 = D[(D.periods == "1981-1995 vs 2011-2025") & (D.run == "era5_1981_2025")]
    print("since 1981:"); print(d1[d1.unit.isin(["global", "drylands", "humid (AI>=0.65)", "Africa"])][["run", "unit", "hazard", "population", "hazard_sym", "hazard_change_fixedpop_pct"]].to_string(index=False))
    print("Africa share of the global rise, other hazard runs:")
    print(D[(D.unit == "Africa") & (D.kind == "full")][["run", "periods", "dE_share_of_global", "pop_share_late"]].to_string(index=False))
    ex = pd.read_csv(DR / "exposure/exposure_summary.csv")
    print(ex[ex.exp.isin(["era5_1950_2025", "cruP_era5PET_1950_2025", "gpccP_era5PET_1950_2020", "era5_1950_2020"])][["exp", "pop", "f_early", "f_late", "f_pct", "f_ts_1979", "E_early_bn", "E_late_bn", "share_hazard", "share_population", "share_interaction"]].to_string(index=False))
    # ---- E modes ----
    print("\n== 12. E: modes ==")
    print(pd.read_csv(DR / "modes/pixel_corr_fdr.csv").sort_values("land_share_fdr_sig", ascending=False).head(10)[["mode", "season", "land_share_fdr_sig"]].to_string(index=False))
    tl = pd.read_csv(DR / "modes/trend_leakage.csv"); print(tl[tl.group == "land"].T.to_string())
    ag = pd.read_csv(DR / "modes/aggregate_corr.csv"); print(ag[(ag.group == "land")].sort_values("p").head(8)[["season", "mode", "r", "p", "p_eff"]].to_string(index=False))
    print(pd.read_csv(DR / "modes/pixel_regression.csv").to_string(index=False))
    lc = pd.read_csv(DR / "modes/lead_corr.csv"); print(lc[lc.group == "land"].sort_values("r", ascending=False).head(4).to_string(index=False))
out = buf.getvalue(); print(out)
(DR / "paper_numbers/results_text_numbers.txt").write_text(out)
