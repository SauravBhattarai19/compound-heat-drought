"""Figures of the npj Natural Hazards R1 revision (2026-12-01).

Companion to chd.nature_figures: the submitted figures stay reproducible there, and this module redraws
only what the revision changes, with the same style, helpers, and caches. Changes:
  * per-pixel significance is the autocorrelation-corrected Mann-Kendall test with a 10% false-discovery
    rate (analysis_data/pixel_significance), replacing the uncorrected test (E.1);
  * the metric policy of the revision: change between the 1950-1979 and 1996-2025 means (95% CI from
    the autocorrelation-adjusted effective sample size) is primary, the least-squares (OLS) trend over
    1979-2025 secondary (Reviewer 1's recommendation, R1.5; Theil-Sen until 2026-12-02); Pettitt change points,
    three-segment fits, and full-record fit lines are removed (R1.4, R1.6);
  * the P/PET separation uses the variance-preserving detrended-component design (R3.3, R2.1);
  * exposure uses HYDE 3.5 annual population and cropland; the rainfed/irrigated panel is dropped
    (R3.1, R1.7);
  * new SI figure: ERA5 minus gauge precipitation (R1.3a).
Every statistic comes from analysis/statistics/robust_stats (the revision's tests) or from
the CSVs in analysis_data/. Outputs: figures/manuscript/nature_R1/ (PDF + PNG) and, for the paper,
figures/paper_R1/.

    python3 src/chd/revision_figures.py               # all
    python3 src/chd/revision_figures.py fig3 S_drift
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT, ROOT / "analysis/statistics"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from chd import nature_figures as nf  # noqa: E402
from chd.nature_figures import (  # noqa: E402,F401
    mpl, plt, pe, Line2D, Patch, Rectangle, ListedColormap, BoundaryNorm, linregress,
    RC, W1, W2, MM, INK, INK2, MUTED, GRID, AXIS, LANDBG, NEUTRAL, COMPOUND, HEAT, DROUGHT, VAR_COL, VAR_NAME,
    P_COL, PET_COL, PERSON, AREA, AI_COLS, AI_LABELS, AI_EDGES, DIV, SEQ_RED, UNIT_C, UNIT_CT, UNIT_M, UNIT_MT,
    YEARS, EARLY, LATE, CHANGE_LEVELS, CHANGE_VMAX, CLASSES, CLASS_TICK, RING_W, RING_H, RING_YMAX, RING_YTICKS,
    _fig, _ax, plabel, _ts, _runmean, _num, _style_xy, fields, series, table, map_ax, map_aspect, coast,
    land_bg, mesh, stipple, contour_mask, cbar, binned, _cartopy, _ring_map, _ring_panel_axes, _symlog_binned,
    _ai_class_of, save)
import robust_stats as RS  # noqa: E402

DR = ROOT / "analysis_data"
nf.PAPER_FIGDIR = nf.C.FIG_DIR / "paper_R1"
nf.NATDIR = nf.C.FIG_DIR / "manuscript" / "nature_R1"
AFRICA = ["SAH", "WAF", "CAF", "NEAF", "SEAF", "WSAF", "ESAF", "MDG"]
CROP = "#8a6d3b"

# ------------------------------------------------------------------------------------------------ data
_D: dict = {}


def data() -> dict:
    """Per-land-cell annual counts, weights, HYDE layers, and FDR significance flags."""
    if _D:
        return _D
    # compact copies of the input caches, written by analysis/paper_numbers/land_cells.py (archived on Zenodo)
    E = np.load(DR / "paper_numbers/land_cells_1950_2025.npz")
    c = np.load(DR / "swap/era5_1950_2025_cells.npz")
    cell = E["cell"]
    _D.update(cell=cell, ai=E["ai"], ar6=E["ar6"],
              w=np.cos(np.deg2rad(E["lat"][cell // E["lon"].size])),
              compound=c["compound"].astype(np.float64), drought=c["drought"].astype(np.float64),
              heat=E["heat"].astype(np.float64))
    import xarray as xr
    with xr.open_dataset(DR / "exposure/hyde35_population_cropland_1950_2025.nc") as HY:
        assert np.array_equal(HY["year"].values, YEARS)
        _D.update({k: HY[v].values.reshape(YEARS.size, -1)[:, cell].astype(np.float64)
                   for k, v in (("pop", "pop"), ("crop", "cropland"))})
    PX = np.load(DR / "pixel_significance/pixel_tests_era5.npz")
    assert np.array_equal(PX["cell"], cell)
    for v in ("compound", "heat", "drought"):
        sig, z = PX[f"{v}_1950-2025_sigfdr"], PX[f"{v}_1950-2025_z"]
        _D[f"{v}_up"], _D[f"{v}_dn"] = sig & (z > 0), sig & (z < 0)
    from chd import regions
    tab = regions.ar6_region_table()
    ab = dict(zip(tab.region_index, tab.abbrev))
    _D["ab"] = np.array([ab.get(int(i), "") if np.isfinite(i) else "" for i in _D["ar6"]])
    _D["africa"] = np.isin(_D["ab"], AFRICA)
    return _D


def to2d(v, fill=np.nan):
    D = data()
    out = np.full(721 * 1440, fill, dtype=np.asarray(v).dtype if fill is not np.nan else float)
    out[D["cell"]] = v
    return out.reshape(721, 1440)


def unit_series(var, mask, weight="area"):
    """Weighted annual series of a land unit: area (cos lat), 'pop' or 'crop' (HYDE, annual)."""
    D = data()
    A = D[var]
    if weight == "area":
        w = D["w"] * mask
        return A @ w / w.sum()
    Wt = D[weight] * mask
    return (A * Wt).sum(1) / Wt.sum(1)


def stats(y):
    """Revision metrics: period change (effective-n t interval) and OLS trend 1979-2025 (AR(1)-adjusted t; R1.5)."""
    p = RS.period_diff(y, YEARS, EARLY, LATE)
    k = YEARS >= 1979
    o = RS.ols_trend(y[k])
    return dict(early=p["early_mean"], late=p["late_mean"], change=p["diff"], lo=p["diff_lo"], hi=p["diff_hi"],
                pct=p["pct"], p=p["p_diff"], tr79=o["slope"] * 10, tr79_lo=o["lo"] * 10, tr79_hi=o["hi"] * 10, p79=o["p"])


def ols_line(y, k):
    """OLS fit over the years selected by k (for drawing)."""
    t = YEARS[k].astype(float); b, a = np.polyfit(t, y[k], 1)
    return t, a + b * t


def S1():
    return pd.read_csv(DR / "paper_numbers/S1_units_era5.csv")


def use_fdr_fields():
    """Replace the cached per-pixel significance flags by the AR(1)+FDR flags (in memory only)."""
    D = data()
    F = nf.fields().copy(deep=True)
    for v in ("compound", "heat", "drought"):
        F[f"{v}_sigup"].values[:] = to2d(D[f"{v}_up"], False)
        F[f"{v}_sigdn"].values[:] = to2d(D[f"{v}_dn"], False)
    nf._F = F
    return F


def _patched(fn, reps):
    """Recompile a nature_figures function with literal source replacements (in its own namespace)."""
    src = inspect.getsource(fn)
    for a, b in reps:
        assert a in src, (fn.__name__, a[:60])
        src = src.replace(a, b)
    ns = nf.__dict__
    exec(compile(src, f"<revision {fn.__name__}>", "exec"), ns)
    return ns[fn.__name__]


def _fmt(x, d=2, sign=False):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−")


# ------------------------------------------------------------------------------------------------ Fig. 2
def fig2():
    use_fdr_fields()
    f = _patched(nf.fig_change_maps, [('label="Not significant (p ≥ 0.05)"',
                                       'label="Not significant (FDR 10%)"')])
    return f()


# ------------------------------------------------------------------------------------------------ Fig. 3
def fig3():
    D = data()
    allm = np.ones(D["w"].size, bool)
    with plt.rc_context(RC):
        H = 92.0
        fig = _fig(W2, H)
        x0, wL = 17.0, 162.0
        hP, gap, y0 = 23.0, 4.2, 9.0
        axes = {}
        for v, i in (("compound", 2), ("heat", 1), ("drought", 0)):
            ax = _ax(fig, x0, y0 + i * (hP + gap), wL, hP)
            axes[v] = ax
            y = unit_series(v, allm)
            st = stats(y)
            col = VAR_COL[v]
            ax.plot(YEARS, y, color=col, lw=0.8, zorder=3)
            ax.plot(YEARS, y, "o", ms=1.7, mfc=col, mec="white", mew=0.25, zorder=4)
            for (a, b), m in ((EARLY, st["early"]), (LATE, st["late"])):
                ax.plot([a, b], [m, m], color=MUTED, lw=1.2, zorder=2, solid_capstyle="butt")
            tt, fit = ols_line(y, YEARS >= 1979)
            ax.plot(tt, fit, color=INK, lw=1.2, zorder=5)
            lo, hi = np.nanmin(y), np.nanmax(y)
            pad = 0.10 * (hi - lo)
            ax.set_ylim(lo - pad, hi + 3.2 * pad)
            ax.set_xlim(1949, 2026)
            ax.set_xticks(np.arange(1950, 2030, 10))
            ax.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
            if v != "drought":
                ax.tick_params(labelbottom=False)
            _style_xy(ax)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
            ax.set_ylabel(f"{VAR_NAME[v]} months\n({UNIT_M})" if v != "compound"
                          else f"Compound frequency\n({UNIT_C})", fontsize=6.2)
            ptxt = "p < 0.001" if st["p"] < 0.001 else f"p = {st['p']:.3f}"
            ax.text(0.085, 0.965,
                    f"Mean {st['early']:.2f} (1950–1979) → {st['late']:.2f} (1996–2025): change "
                    f"{_fmt(st['change'], sign=True)} [{_fmt(st['lo'])}, {_fmt(st['hi'])}], {st['pct']:+.0f}%, {ptxt}"
                    .replace("-", "\u2212"), transform=ax.transAxes, fontsize=5.6, color=INK2, ha="left", va="top")
            ax.text(0.085, 0.80, f"Trend 1979–2025: {_fmt(st['tr79'], sign=True)} "
                    f"[{_fmt(st['tr79_lo'])}, {_fmt(st['tr79_hi'])}] per decade",
                    transform=ax.transAxes, fontsize=5.6, color=INK, ha="left", va="top")
            ax.text(0.006, 0.965, VAR_NAME[v], transform=ax.transAxes, fontsize=6.5, fontweight="bold",
                    color=INK, ha="left", va="top")
        axes["drought"].set_xlabel("Year")
        for v, letter in zip(("compound", "heat", "drought"), "abc"):
            plabel(axes[v], letter, dx=-30)
        fig.legend(handles=[Line2D([], [], color=COMPOUND, lw=0.8, marker="o", ms=1.7, mec="white", mew=0.25,
                                   label="Annual land mean (area-weighted)"),
                            Line2D([], [], color=MUTED, lw=1.2, label="1950–1979 and 1996–2025 means"),
                            Line2D([], [], color=INK, lw=1.2, label="Least-squares trend, 1979–2025")],
                   loc="upper center", bbox_to_anchor=(0.55, 1.0), ncol=3, fontsize=5.6)
        return save(fig, "fig3_global_record", "fig3_global_record")


# ------------------------------------------------------------------------------------------------ rings
def _rev_panel(ax, y, var, ymax, yticks, change=None, sig=True, title=None, show_x=False, show_y=True, big=False):
    col = VAR_COL[var]
    ax.plot(YEARS, np.clip(y, 0, ymax), "o", ms=1.9 if big else 1.15, mfc=col, mec="none", alpha=0.75, zorder=2,
            clip_on=False)
    for (a, b) in (EARLY, LATE):
        kk = (YEARS >= a) & (YEARS <= b)
        ax.plot([a, b], [y[kk].mean()] * 2, color=MUTED, lw=1.1 if big else 0.85, zorder=2.5, solid_capstyle="butt")
    tt, fit = ols_line(y, YEARS >= 1979)
    ax.plot(tt, fit, color=INK, lw=1.1 if big else 0.8, zorder=3)
    ax.set_xlim(1948, 2027); ax.set_ylim(0, ymax)
    ax.set_xticks([1950, 2025]); ax.set_yticks(yticks)
    ax.tick_params(length=1.4, width=0.4, pad=0.8, labelsize=5.6 if big else 4.6)
    ax.set_yticklabels([str(t) if i in (0, len(yticks) - 1) else "" for i, t in enumerate(yticks)])
    if not show_x:
        ax.set_xticklabels([])
    else:
        ax.set_xticklabels(["1950", "2025"])
        for lab, ha in zip(ax.get_xticklabels(), ("left", "right")):
            lab.set_ha(ha)
    if not show_y:
        ax.set_yticklabels([])
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(0.4)
    if title is not None:
        ax.text(0.0, 1.02, title, transform=ax.transAxes, fontsize=6.2 if big else 5.4, fontweight="bold",
                ha="left", va="bottom", color=INK)
    if change is not None:
        ax.text(1.0, 1.02, _fmt(change, sign=True), transform=ax.transAxes, fontsize=6.0 if big else 5.0,
                fontweight="bold" if sig else "normal", color=INK if sig else MUTED, ha="right", va="bottom")


RING_LEVELS = {"compound": [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0],
               "heat": [1, 2, 3, 4, 5, 6],
               "drought": [-1.0, -0.5, -0.25, 0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5]}


def fig_ring(var="compound", name=None):
    from chd import manuscript_figures as mf
    R = nf.reg_series()
    s1 = S1()
    s1 = s1[(s1.kind == "AR6") & (s1["var"] == var)].set_index("unit")
    ymax, yt = RING_YMAX[var], RING_YTICKS[var]
    lv = RING_LEVELS[var]
    with plt.rc_context(RC):
        fig = _fig(RING_W, RING_H)
        if var == "drought":
            cmap, norm = binned(lv, DIV, center=0, vmax=2.6, extend="neither")
        elif var == "heat":
            cmap, norm = binned(lv, SEQ_RED, extend="neither")
        else:
            cmap, norm = binned(lv, SEQ_RED, extend="min")
            cmap.set_under(DIV(0.38))
        change = {ab: s1.loc[ab, "change"] for ab in mf.SLOTS}
        hatch = {ab: s1.loc[ab, "p_change"] >= 0.05 for ab in mf.SLOTS}
        axm, x0, wmap = _ring_map(fig, change, cmap, norm, hatch=hatch)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        unit = UNIT_C if var == "compound" else UNIT_M
        cb = cbar(fig, sm, x0 + 18, 52.5, wmap - 36, 1.6, f"{VAR_NAME[var]} change, 1996–2025 minus 1950–1979 ({unit})",
                  ticks=lv, extend="min" if var == "compound" else None)
        cb.ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
        D = data()
        g = unit_series(var, np.ones(D["w"].size, bool))
        gs_ = stats(g)
        kax = _ax(fig, x0 + 11, 19.0, 32.0, 19.0)
        _rev_panel(kax, g, var, ymax, yt, change=gs_["change"], sig=gs_["p"] < 0.05, title="Global land (key)",
                   show_x=True, big=True)
        kax.set_ylabel(f"{VAR_NAME[var]}\n({UNIT_C if var == 'compound' else UNIT_M})", fontsize=5.4)
        kx = x0 + 48
        items = [("o", VAR_COL[var], "Annual mean (area-weighted)"),
                 ("m", MUTED, "1950–1979 and 1996–2025 means"),
                 ("-", INK, "Least-squares trend, 1979–2025"),
                 ("t", INK, "Change (bold: p < 0.05)"),
                 ("h", INK2, "Map hatching: change not significant")]
        for i, (m, c, t) in enumerate(items):
            yy = 36.0 - i * 3.7
            kk = _ax(fig, kx, yy - 1.0, 3.2, 2.0)
            kk.set_axis_off(); kk.set_xlim(0, 1); kk.set_ylim(0, 1)
            if m == "o":
                kk.plot([0.25, 0.5, 0.75], [0.4, 0.65, 0.5], "o", ms=1.9, mfc=c, mec="none", alpha=0.75)
            elif m == "m":
                kk.plot([0, 1], [0.5, 0.5], color=c, lw=1.1)
            elif m == "-":
                kk.plot([0, 1], [0.3, 0.7], color=c, lw=1.1)
            elif m == "t":
                kk.text(0.5, 0.5, _fmt(gs_["change"], sign=True), fontsize=5.4, fontweight="bold", color=INK,
                        ha="center", va="center")
            elif m == "h":
                kk.add_patch(Rectangle((0.05, 0.05), 0.9, 0.9, facecolor=cmap(0.5), edgecolor=INK2, hatch="//////", lw=0))
            fig.text((kx + 4.6) / RING_W, yy / RING_H, t, fontsize=5.4, va="center", ha="left", color=INK)
        axes = _ring_panel_axes(fig)
        bottom_row = {"WAF", "SAH", "WSAF", "CAF", "ESAF", "SEAF", "NEAF", "MDG"}
        for ab, ax in axes.items():
            _rev_panel(ax, R[f"{ab}|{var}"].values, var, ymax, yt, change=change[ab], sig=not hatch[ab], title=ab,
                       show_x=ab in bottom_row)
        name = name or f"fig4_ring_{var}"
        return save(fig, name, name)


# ------------------------------------------------------------------------------------------------ Fig. 5
def fig5():
    F = fields()
    D = data()
    acs = table("aridity_class_stats").set_index("class")
    dec = table("aridity_driver_decomposition").set_index("class")
    rs = table("regional_stats").set_index("abbrev")
    s1 = S1()
    cf = pd.read_csv(DR / "counterfactual_v2/detrended_cf_cubic.csv")
    cf = cf[cf.data == "ERA5"].set_index(["group", "var"])
    cls = np.digitize(D["ai"], AI_EDGES[1:-1])
    cst = {(c, v): stats(unit_series(v, cls == i)) for i, c in enumerate(CLASSES) for v in ("compound", "heat", "drought")}
    with plt.rc_context(RC):
        H = 158.0
        fig = _fig(W2, H)
        wa = 96.0
        axa = map_ax(fig, 0.0, H - 4.5 - wa * map_aspect(), wa)
        cmap = ListedColormap(AI_COLS)
        norm = BoundaryNorm(AI_EDGES[:-1] + [10.0], cmap.N)
        mesh(axa, np.where(np.isfinite(F["ai"].values), np.minimum(F["ai"].values, 9.0), np.nan), cmap, norm)
        contour_mask(axa, F["desert"].values, INK, lw=0.3)
        coast(axa, lw=0.2)
        axa.legend(handles=[Patch(facecolor=AI_COLS[i], edgecolor="none",
                                  label=f"{AI_LABELS[i]}  {acs.loc[CLASSES[i], 'land_area_share'] * 100:.0f}%")
                            for i in range(5)] + [Line2D([], [], color=INK, lw=0.6, label="Köppen desert (BW)")],
                   loc="lower left", bbox_to_anchor=(0.0, 0.0), fontsize=5.3, title="UNEP class, share of land",
                   title_fontsize=5.3, handlelength=1.1, handleheight=0.8, alignment="left")
        plabel(axa, "a", dx=2, dy=-4)
        # (b)
        axb = _ax(fig, 113.0, H - 46.0, 67.0, 39.0)
        S = series()
        for i, c in enumerate(CLASSES):
            y = S[f"{c}|compound"].values
            axb.plot(YEARS, _runmean(y, 11), color=AI_COLS[i], lw=1.3 if i in (0, 4) else 0.9,
                     label=f"{AI_LABELS[i]}  {_fmt(cst[(c, 'compound')]['change'], sign=True)}",
                     zorder=3 if i in (0, 4) else 2)
        axb.set_xlim(1950, 2025); axb.set_xticks([1950, 1970, 1990, 2010])
        axb.xaxis.set_minor_locator(mpl.ticker.MultipleLocator(5))
        axb.set_ylabel(f"Compound frequency\n({UNIT_C}, 11-yr mean)")
        axb.set_xlabel("Year")
        _style_xy(axb)
        axb.legend(loc="upper left", fontsize=5.3, title=f"Change, 1996–2025 minus 1950–1979", title_fontsize=5.3,
                   alignment="left", handlelength=1.2)
        plabel(axb, "b", dx=-25)
        # (c-e)
        yrow = H - 98.0
        hp = 36.0
        xs = [14.0, 76.0, 138.0]
        ylims = {"compound": (0, 2.45), "heat": (0, 5.8), "drought": (-0.15, 2.7)}
        for k, (v, letter) in enumerate(zip(("compound", "heat", "drought"), "cde")):
            ax = _ax(fig, xs[k], yrow, 43.0, hp)
            for i, c in enumerate(CLASSES):
                r = cst[(c, v)]
                sig = r["p"] < 0.05
                ax.plot([i, i], [r["lo"], r["hi"]], color=AI_COLS[i], lw=0.9, zorder=2)
                ax.plot(i, r["change"], "o", ms=4.2, mfc=AI_COLS[i] if sig else "white", mec=AI_COLS[i], mew=0.9, zorder=3)
                if v != "heat":
                    q = cf.loc[(c, v)]
                    ax.plot(i + 0.3, q["PETcontrib_change"], marker="^", ms=3.3, mfc=PET_COL, mec="white", mew=0.3,
                            ls="", zorder=4)
                    ax.plot(i + 0.3, q["Pcontrib_change"], marker="v", ms=3.3, mfc=P_COL, mec="white", mew=0.3,
                            ls="", zorder=4)
            if v != "drought":   # the humid drought change is small and data-set dependent: no ratio
                ratio = cst[("hyper-arid", v)]["change"] / cst[("humid", v)]["change"]
                ax.text(0.98, 0.97, f"hyper-arid / humid\n= {ratio:.1f}×", transform=ax.transAxes, fontsize=5.6,
                        ha="right", va="top", color=INK, linespacing=1.1)
            ax.axhline(0, color=AXIS, lw=0.5, zorder=1)
            ax.set_xlim(-0.5, 4.7); ax.set_ylim(*ylims[v])
            ax.set_xticks(range(5)); ax.set_xticklabels(CLASS_TICK, fontsize=5.2)
            ax.tick_params(axis="x", length=0)
            ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
            ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
            _style_xy(ax)
            ax.set_ylabel(f"{VAR_NAME[v]} change\n({UNIT_C if v == 'compound' else UNIT_M})")
            ax.text(0.02, 0.97, VAR_NAME[v] + (" months" if v != "compound" else ""), transform=ax.transAxes,
                    fontsize=6.3, fontweight="bold", ha="left", va="top")
            plabel(ax, letter, dx=-27)
        fig.legend(handles=[
            Line2D([], [], ls="-", marker="o", ms=4, color=INK2, mfc=INK2, mec=INK2, lw=0.8,
                   label="Change 1996–2025 minus 1950–1979, 95% CI (filled: p < 0.05)"),
            Line2D([], [], ls="", marker="^", ms=3.5, mfc=PET_COL, mec="white", label="Part carried by the change in PET"),
            Line2D([], [], ls="", marker="v", ms=3.5, mfc=P_COL, mec="white", label="Part carried by the change in P")],
            loc="lower center", bbox_to_anchor=(0.5, (yrow + hp + 4.2) / H), ncol=3, fontsize=5.4)
        # (f, g) regional change scatter
        y3 = 12.0; h3 = 37.0
        reg = {v: s1[(s1.kind == "AR6") & (s1["var"] == v)].set_index("unit")["change"] for v in ("compound", "heat", "drought")}
        abbr = reg["compound"].index
        colr = [AI_COLS[_ai_class_of(rs.loc[a, "area_weighted_log_mean_ai"])] for a in abbr]
        from scipy.stats import pearsonr
        rr = {v: pearsonr(reg[v].values, reg["compound"].values)[0] for v in ("heat", "drought")}
        # Steiger's Z (formula of Meng et al. 1992), as in paper_numbers/results_text_numbers.py; was typed by hand before 2027-01-01
        rhd = pearsonr(reg["heat"].values, reg["drought"].values)[0]; rm2 = (rr["drought"] ** 2 + rr["heat"] ** 2) / 2
        ff = min((1 - rhd) / (2 * (1 - rm2)), 1.0); hh = (1 - ff * rm2) / (1 - rm2)
        Zs = (np.arctanh(rr["drought"]) - np.arctanh(rr["heat"])) * np.sqrt((len(abbr) - 3) / (2 * (1 - rhd) * hh))
        from scipy.stats import norm as _nd
        ps_ = 2 * _nd.sf(abs(Zs)); ptz = "p < 0.001" if ps_ < 0.001 else f"p = {ps_:.3f}"
        offs = {"drought": {"SAH": (3, -3), "ARP": (-4, 2), "SAS": (3, -1), "NES": (-4, -3), "MDG": (-4, 1)},
                "heat": {"SAH": (-4, 0), "ARP": (-4, -3), "SAS": (3, -1), "NES": (3, -1), "MDG": (-4, 1)}}
        for k, (v, letter, x) in enumerate((("drought", "f", 14.0), ("heat", "g", 69.0))):
            ax = _ax(fig, x, y3, 43.0, h3)
            xv = reg[v].values; yv = reg["compound"].values
            ax.scatter(xv, yv, s=9, c=colr, edgecolors="white", linewidths=0.35, zorder=3)
            lr = linregress(xv, yv)
            xx = np.linspace(xv.min(), xv.max(), 10)
            ax.plot(xx, lr.intercept + lr.slope * xx, color=VAR_COL[v], lw=0.9, zorder=2)
            ax.text(0.03, 0.97, f"r = {rr[v]:.2f}", transform=ax.transAxes, fontsize=6, ha="left", va="top")
            for ab, o in offs[v].items():
                ax.annotate(ab, (reg[v][ab], reg["compound"][ab]), xytext=o, textcoords="offset points", fontsize=4.8,
                            color=INK2, ha="left" if o[0] > 0 else "right", va="center")
            ax.set_xlabel(f"{VAR_NAME[v]}-month change ({UNIT_M})")
            if k == 0:
                ax.set_ylabel(f"Regional compound change\n({UNIT_C})")
                ax.axvline(0, color=AXIS, lw=0.5, zorder=1)
            else:
                ax.set_yticklabels([])
                ax.text(0.97, 0.03, f"Steiger Z = {Zs:.2f}, {ptz}\n" + "(r$_{drought}$ vs r$_{heat}$)",
                        transform=ax.transAxes, fontsize=5.2, ha="right", va="bottom", color=INK2, linespacing=1.15)
            ax.set_ylim(-0.25, 2.2)
            ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
            _style_xy(ax, grid_y=True, grid_x=True)
            plabel(ax, letter, dx=-27 if k == 0 else -8)
        # (h) unchanged
        ax = _ax(fig, 138.0, y3, 43.0, h3)
        for i, c in enumerate(CLASSES):
            d = dec.loc[c]
            yy = 4 - i
            a, b = d["p_drought_given_noheat"], d["p_drought_given_heat"]
            ax.plot([a, b], [yy, yy], color=AI_COLS[i], lw=1.0, zorder=2)
            ax.plot(a, yy, "o", ms=3.8, mfc="white", mec=AI_COLS[i], mew=0.9, zorder=3)
            ax.plot(b, yy, "o", ms=3.8, mfc=AI_COLS[i], mec=AI_COLS[i], mew=0.9, zorder=3)
            ax.text(0.375, yy, f"{b / a:.1f}×", fontsize=5.6, va="center", ha="right", color=INK)
        ax.set_yticks(range(5)); ax.set_yticklabels(list(reversed([t.replace("\n", "") for t in CLASS_TICK])), fontsize=5.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0.0, 0.38); ax.set_ylim(-0.6, 4.9)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        _style_xy(ax, grid_y=False, grid_x=True)
        ax.set_xlabel("Probability that a month is a drought month")
        ax.legend(handles=[Line2D([], [], ls="", marker="o", ms=3.8, mfc="white", mec=INK2, label="No heatwave"),
                           Line2D([], [], ls="", marker="o", ms=3.8, mfc=INK2, mec=INK2, label="Heatwave month")],
                  loc="lower center", bbox_to_anchor=(0.45, 0.98), ncol=2, fontsize=5.3)
        plabel(ax, "h", dx=-27)
        return save(fig, "fig5_aridity_mechanism", "fig5_aridity_mechanism")


# ------------------------------------------------------------------------------------------------ Fig. 6
def fig6():
    ccrs, _ = _cartopy()
    F = fields()
    meta = {m["letter"]: m for m in json.loads((nf.CACHE / "patches.json").read_text())}
    name2L = {m["name"]: L for L, m in meta.items()}
    s1 = S1()
    s1 = s1[(s1.kind == "desert") & (s1["var"] == "compound")].copy()
    s1["L"] = s1.unit.map(name2L)
    ps = s1.set_index("L")
    s2 = pd.read_csv(DR / "paper_numbers/S2_units_across_W1_summary.csv")
    s2 = s2[(s2.kind == "desert") & (s2["var"] == "compound")].set_index("unit")
    dv = pd.read_csv(DR / "text_checks/desert_vs_host.csv").set_index("desert")
    order = ps.sort_values("change").index.tolist()
    lv = [-1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5]
    cmap, norm = binned(lv, DIV, center=0, vmax=2.6, extend="neither")
    with plt.rc_context(RC):
        H = 80.0
        fig = _fig(W2, H)
        ext = [-125, 150, -56, 55]
        wa = 110.0
        ha = wa * map_aspect(ext, "plate")
        axa = map_ax(fig, 0.0, H - 3.0 - ha, wa, extent=ext, proj="plate")
        axa.set_aspect("auto")
        land_bg(axa, "#ecebe6")
        lab = F["patch"].values
        val = np.full(lab.shape, np.nan)
        for L, m in meta.items():
            val[lab == m["id"]] = ps.loc[L, "change"]
        axa.pcolormesh(F["longitude"].values, F["latitude"].values, val, cmap=cmap, norm=norm,
                       transform=ccrs.PlateCarree(), rasterized=True, zorder=1, shading="nearest")
        coast(axa, lw=0.25, color="#8a8984")
        for L, m in meta.items():
            axa.text(m["clon"], m["clat"], L, transform=ccrs.PlateCarree(), fontsize=5.6, ha="center", va="center",
                     color=INK, zorder=5, bbox=dict(boxstyle="circle,pad=0.18", fc="white", ec=INK2, lw=0.4))
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
        cb = cbar(fig, sm, 25.0, H - 3.0 - ha - 6.0, 60.0, 1.6,
                  f"Patch compound change, 1996–2025 minus 1950–1979 ({UNIT_C})", ticks=lv)
        cb.ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
        plabel(axa, "a", dx=1, dy=-1)
        yb, hb = 10.0, H - 15.5   # 1.5 mm lower than before, so the "Data sets" heading is not cut off
        axb = _ax(fig, 138.0, yb, 22.0, hb)
        axc = _ax(fig, 163.0, yb, 18.0, hb)
        for i, L in enumerate(order):
            r = ps.loc[L]
            n = meta[L]["name"]
            sig = r["p_change"] < 0.05
            col = cmap(norm(r["change"]))
            axb.plot([r["change_lo"], r["change_hi"]], [i, i], color=INK2, lw=0.8, zorder=2)
            axb.plot(dv.loc[n, "host_change"], i, marker="|", ms=5.0, mew=1.0, color=MUTED, zorder=2)
            axb.plot(r["change"], i, "o", ms=4.0, mfc=col if sig else "white", mec=INK, mew=0.5, zorder=3)
            axb.text(2.95, i, f"{int(s2.loc[n, 'n_sig_increase_change'])}", fontsize=5.2, color=INK2, ha="right",
                     va="center")
            axc.plot([r["early"], r["late"]], [i, i], color=MUTED, lw=0.9, zorder=2)
            axc.plot(r["early"], i, "o", ms=3.4, mfc="white", mec=INK2, mew=0.7, zorder=3)
            axc.plot(r["late"], i, "o", ms=3.4, mfc=INK2, mec=INK2, mew=0.7, zorder=3)
        axb.set_yticks(range(len(order)))
        axb.set_yticklabels([f"{L}  {meta[L]['name']} ({dv.loc[meta[L]['name'], 'host']})" for L in order], fontsize=5.6)
        axb.axvline(0, color=AXIS, lw=0.5, zorder=1)
        axb.set_xlim(-1.9, 3.0); axb.set_xticks([-1, 0, 1, 2])
        axb.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
        axb.set_ylim(-0.7, len(order) - 0.3)
        axb.tick_params(axis="y", length=0)
        _style_xy(axb, grid_y=False, grid_x=True)
        axb.set_xlabel(f"Change\n({UNIT_C})", fontsize=5.8)
        axb.text(2.95, len(order) - 0.1, "Data\nsets", fontsize=4.8, color=INK2, ha="right", va="bottom", linespacing=1.0)
        axc.set_yticks(range(len(order))); axc.set_yticklabels([])
        axc.tick_params(axis="y", length=0)
        axc.set_ylim(-0.7, len(order) - 0.3); axc.set_xlim(0, 2.8); axc.set_xticks([0, 1, 2])
        _style_xy(axc, grid_y=False, grid_x=True)
        axc.set_xlabel(f"30-yr mean\n({UNIT_C})", fontsize=5.8)
        plabel(axb, "b", dx=-60, dy=1)
        plabel(axc, "c", dx=-4, dy=1)
        fig.legend(handles=[
            Line2D([], [], ls="", marker="o", ms=4, mfc=cmap(norm(1.75)), mec=INK, mew=0.5, label="Patch change, p < 0.05"),
            Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=INK, mew=0.5, label="Patch change, not significant"),
            Line2D([], [], color=INK2, lw=0.8, label="95% CI (effective sample size)"),
            Line2D([], [], ls="", marker="|", ms=5, mew=1.0, color=MUTED, label="Host AR6 region change"),
            Line2D([], [], ls="", marker="o", ms=3.4, mfc="white", mec=INK2, label="1950–1979 mean (c)"),
            Line2D([], [], ls="", marker="o", ms=3.4, mfc=INK2, mec=INK2, label="1996–2025 mean (c)")],
            loc="lower left", bbox_to_anchor=(2.0 / W2, 0.5 / H), ncol=3, fontsize=5.4)
        return save(fig, "fig6_deserts", "fig6_deserts")


# ------------------------------------------------------------------------------------------------ Fig. 7
def exposure_change_1deg():
    """Change in total exposure per 1-degree cell, HYDE annual population (10^3 person-months/yr)."""
    D = data()
    E = D["compound"] * D["pop"]
    ke = (YEARS >= EARLY[0]) & (YEARS <= EARLY[1]); kl = (YEARS >= LATE[0]) & (YEARS <= LATE[1])
    dE = to2d(E[kl].mean(0) - E[ke].mean(0), 0.0)
    land = to2d(np.ones(D["w"].size, bool), False)
    dE1 = np.nan_to_num(dE)[:720].reshape(180, 4, 360, 4).sum((1, 3)) / 1e3
    l1 = land[:720].reshape(180, 4, 360, 4).max((1, 3))
    return np.where(l1 & (dE1 != 0), dE1, np.nan), l1


def fig7():
    ccrs, _ = _cartopy()
    F = use_fdr_fields()
    D = data()
    land = F["land"].values.astype(bool)
    late = (YEARS >= LATE[0]) & (YEARS <= LATE[1])
    cellkm2 = (6371.0088 ** 2 * np.deg2rad(0.25) *
               np.abs(np.sin(np.deg2rad(np.clip(np.repeat(F["latitude"].values, 1440).reshape(721, 1440) + 0.125, -90, 90)))
                      - np.sin(np.deg2rad(np.clip(np.repeat(F["latitude"].values, 1440).reshape(721, 1440) - 0.125, -90, 90)))))
    crop2d = to2d(D["crop"][late].mean(0), 0.0)
    cropmask = land & (crop2d / cellkm2 >= 0.01)
    dec = pd.read_csv(DR / "exposure/decomposition_by_unit.csv")
    dec = dec[dec.run == "era5_1950_2025"].set_index("unit")
    with plt.rc_context(RC):
        H = 152.0
        fig = _fig(W2, H)
        wm = 90.0
        hm = wm * map_aspect()
        ym = H - 3.0 - hm
        # (a)
        axa = map_ax(fig, 0.0, ym, wm)
        land_bg(axa, "#ecebe6")
        cmap, norm = binned(CHANGE_LEVELS["compound"], DIV, center=0, vmax=CHANGE_VMAX["compound"])
        m = mesh(axa, F["compound_change"].values, cmap, norm, mask=cropmask)
        ns = ~(F["compound_sigup"].values.astype(bool) | F["compound_sigdn"].values.astype(bool))
        stipple(axa, ns, step_deg=2.5, size=0.12, mask=cropmask)
        coast(axa, lw=0.2)
        cb = cbar(fig, m, 14.0, ym - 4.0, 62.0, 1.6, f"Compound change over cropland ({UNIT_C})",
                  ticks=CHANGE_LEVELS["compound"], extend="both")
        cb.ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
        sh = pd.read_csv(DR / "text_checks/cropland_pop_sig.csv").set_index("what").loc["cropland km2 weighted"]
        axa.text(0.0, 0.03, f"Cropland (HYDE 3.5)\nsignificant increase on\n{100 * sh.inc:.0f}% of cropland area",
                 transform=axa.transAxes, fontsize=5.3, color=INK2, ha="left", va="bottom", linespacing=1.12)
        plabel(axa, "a", dx=2, dy=-4)
        # (b)
        axb = map_ax(fig, 93.0, ym, wm)
        land_bg(axb, "#ecebe6")
        dE, _ = exposure_change_1deg()
        lat1 = F["latitude"].values[:720].reshape(180, 4).mean(1)
        lon1 = F["longitude"].values.reshape(360, 4).mean(1)
        lv, cm2, nm2 = _symlog_binned()
        mb = axb.pcolormesh(lon1, lat1, dE, cmap=cm2, norm=nm2, transform=ccrs.PlateCarree(), rasterized=True,
                            zorder=1, shading="nearest")
        coast(axb, lw=0.2)
        labd = {1e4: "10$^4$", 1e3: "10$^3$", 1e2: "10$^2$", 10: "10", 1: "1"}
        cbar(fig, mb, 107.0, ym - 4.0, 62.0, 1.6, "Change in exposure (10$^3$ person-months yr$^{-1}$ per 1° cell)",
             ticks=lv, extend="both", ticklabels=[("−" + labd[-t]) if t < 0 else labd[t] for t in lv])
        axb.text(0.0, 0.03, "1996–2025 minus 1950–1979,\nHYDE 3.5 annual population",
                 transform=axb.transAxes, fontsize=5.3, color=INK2, ha="left", va="bottom", linespacing=1.12)
        plabel(axb, "b", dx=2, dy=-4)
        # (c) change by weighting
        units = [("All land", np.ones(D["w"].size, bool)), ("Drylands", D["ai"] < 0.65), ("Humid land", D["ai"] >= 0.65),
                 ("Africa", D["africa"])]
        rows = []
        for wname, wkey, col in (("Per area", "area", AREA), ("Per cropland", "crop", CROP), ("Per person", "pop", PERSON)):
            for uname, msk in units:
                st = stats(unit_series("compound", msk, wkey))
                rows.append((f"{wname}: {uname.lower() if uname != 'Africa' else uname}", st, col))
        y2, h2 = 50.0, 44.0
        axc = _ax(fig, 33.0, y2, 40.0, h2)
        n = len(rows)
        for i, (lab_, st, col) in enumerate(rows):
            yy = n - 1 - i
            axc.plot([st["lo"], st["hi"]], [yy, yy], color=col, lw=0.9, zorder=2)
            axc.plot(st["change"], yy, "o", ms=3.6, mfc=col if st["p"] < 0.05 else "white", mec=col, mew=0.8, zorder=3)
            axc.text(2.28, yy, f"{st['pct']:+.0f}%", fontsize=4.9, color=INK2, ha="right", va="center")
        axc.set_yticks(range(n)); axc.set_yticklabels([r[0] for r in reversed(rows)], fontsize=5.3)
        axc.tick_params(axis="y", length=0)
        for yy in (n - 4.5, n - 8.5):
            axc.axhline(yy, color=GRID, lw=0.5)
        axc.set_xlim(0, 2.3); axc.set_ylim(-0.6, n - 0.4)
        axc.set_xticks([0, 0.5, 1.0, 1.5, 2.0])
        _style_xy(axc, grid_y=False, grid_x=True)
        axc.set_xlabel(f"Change, 1996–2025 minus 1950–1979\n({UNIT_C}; 95% CI)", fontsize=5.6)
        plabel(axc, "c", dx=-87, dy=1)
        # (d) decomposition
        axd = _ax(fig, 92.0, y2, 40.0, h2)
        du = [("global", "All land"), ("drylands", "Drylands"), ("humid", "Humid land"), ("Africa", "Africa")]
        for i, (u, lab_) in enumerate(du):
            r = dec.loc[u]
            dEt = (r.E_late_M - r.E_early_M) / 1e3
            yy = 3 * (len(du) - 1 - i)
            left = 0.0
            for share, col in ((r.hazard, "#b2182b"), (r.population, "#8a8984"), (r.interaction, "#d6604d")):
                axd.barh(yy + 0.55, share * dEt, left=left, height=0.95, color=col, zorder=2)
                left += share * dEt
            left = 0.0
            for share, col in ((r.hazard_sym, "#b2182b"), (r.population_sym, "#8a8984")):
                axd.barh(yy - 0.55, share * dEt, left=left, height=0.95, color=col, zorder=2, hatch="////",
                         edgecolor="white", lw=0)
                left += share * dEt
            axd.text(dEt + 0.08, yy, f"{dEt:.1f}\n({100 * r.hazard_sym:.0f}% hazard)", fontsize=4.9, va="center",
                     ha="left", color=INK, linespacing=1.05)
        axd.set_yticks([3 * (len(du) - 1 - i) for i in range(len(du))]); axd.set_yticklabels([d[1] for d in du], fontsize=5.4)
        axd.tick_params(axis="y", length=0)
        axd.set_xlim(0, 9.8); axd.set_ylim(-1.4, 3 * (len(du) - 1) + 1.4)
        _style_xy(axd, grid_y=False, grid_x=True)
        axd.set_xlabel("Change in total exposure\n(10$^9$ person-months yr$^{-1}$)", fontsize=5.6)
        axd.legend(handles=[Patch(color="#b2182b", label="Hazard"), Patch(color="#8a8984", label="Population"),
                            Patch(color="#d6604d", label="Interaction"),
                            Patch(facecolor="#bdbcb6", hatch="////", edgecolor="white", label="Symmetric split (lower bar)")],
                   loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, fontsize=5.0, handlelength=1.0)
        plabel(axd, "d", dx=-28, dy=12)
        # (e) regional contributions
        axe = _ax(fig, 150.0, y2, 31.0, h2)
        ar = dec[dec.index.str.startswith("AR6:")].copy()
        ar["ab"] = ar.index.str[4:]
        ar = ar.sort_values("dE_share_of_global", ascending=False)
        sel = ar.head(10) if (ar.head(10).ab == "SAS").any() else pd.concat([ar.head(9), ar[ar.ab == "SAS"]])
        for i, (_, r) in enumerate(sel.iterrows()):
            yy = len(sel) - 1 - i
            v = 100 * r.dE_share_of_global
            axe.barh(yy, v, height=0.62, color="#b2182b" if r.ab in AFRICA else "#d6604d", zorder=2)
            axe.plot(100 * r.pop_share_late, yy, marker="|", ms=5.5, mew=1.0, color=INK, zorder=3)
            axe.text(max(v, 100 * r.pop_share_late) + 0.6, yy, f"{v:.0f}% / {100 * r.pop_share_late:.0f}%",
                     va="center", ha="left", fontsize=4.9, color=INK2)
        axe.set_yticks(range(len(sel))); axe.set_yticklabels(list(reversed(sel.ab.tolist())), fontsize=5.5)
        axe.tick_params(axis="y", length=0)
        axe.set_xlim(0, 39)
        _style_xy(axe, grid_y=False, grid_x=True)
        axe.set_xlabel("Share of the global rise in\nexposure (%; tick: share of people)", fontsize=5.6)
        axe.legend(handles=[Patch(color="#b2182b", label="African region"), Patch(color="#d6604d", label="Other")],
                   loc="lower right", bbox_to_anchor=(1.02, 0.02), fontsize=5.0)
        plabel(axe, "e", dx=-20, dy=1)
        # (f) per person vs per area
        y3, h3 = 10.0, 26.0
        axf = _ax(fig, 20.0, y3, 158.0, h3)
        allm = np.ones(D["w"].size, bool)
        for wkey, col, lab_ in (("area", AREA, "Per unit land area"), ("pop", PERSON, "Per person (HYDE 3.5)")):
            y = unit_series("compound", allm, wkey)
            st = stats(y)
            axf.plot(YEARS, y, color=col, lw=0.8, label=f"{lab_}: {st['early']:.2f} → {st['late']:.2f} ({st['pct']:+.0f}%)")
            for (a, b), m_ in ((EARLY, st["early"]), (LATE, st["late"])):
                axf.plot([a, b], [m_, m_], color=col, lw=1.4, alpha=0.9, solid_capstyle="butt")
        axf.set_xlim(1950, 2025); axf.set_xticks(np.arange(1950, 2030, 10))
        axf.set_ylabel(f"Compound\n({UNIT_C})")
        axf.set_xlabel("Year")
        _style_xy(axf)
        axf.legend(loc="upper left", fontsize=5.3, ncol=1, title="1950–1979 → 1996–2025 mean", title_fontsize=5.2,
                   alignment="left")
        plabel(axf, "f", dx=-27, dy=1)
        return save(fig, "fig7_exposure", "fig7_exposure")


# ------------------------------------------------------------------------------------------------ Fig. 1
def fig1():
    """Framework: only panel f changes (period change and 1979-2025 trend; detrended-component separation;
    HYDE exposure)."""
    cf = pd.read_csv(DR / "counterfactual_v2/detrended_cf_cubic.csv")
    cf = cf[(cf.data == "ERA5") & (cf["var"] == "drought")].set_index("group")
    nf._REV_CF = cf
    nf._REV_DE1 = exposure_change_1deg()[0]
    f = _patched(nf.fig_framework, [
        ("""        a1.axvspan(st["pettitt_boot_p05"] - 0.5, st["pettitt_boot_p95"] + 0.5, color="#dddcd6", lw=0)
        a1.plot(YEARS, y, color=COMPOUND, lw=0.8)
        for (a, b) in SEGMENTS:
            k = (YEARS >= a) & (YEARS <= b)
            a1.plot(YEARS[k], _ts(y[k], YEARS[k])[1], color=INK, lw=1.1)""",
         """        a1.plot(YEARS, y, color=COMPOUND, lw=0.8)
        for (a, b) in (EARLY, LATE):
            k = (YEARS >= a) & (YEARS <= b)
            a1.plot([a, b], [y[k].mean()] * 2, color=MUTED, lw=1.2, solid_capstyle="butt")
        k = YEARS >= 1979
        a1.plot(YEARS[k], _ts(y[k], YEARS[k])[1], color=INK, lw=1.1)"""),
        ('a1.set_title("Trends, acceleration, change points"', 'a1.set_title("Change, trend, robustness"'),
        ("""            d = dec.loc[c]
            vals = [d["drought_trend_actual"], d["drought_trend_PET_only"], d["drought_trend_P_only"]]""",
         """            d = _REV_CF.loc[c]
            vals = [d["actual_change"], d["PETcontrib_change"], d["Pcontrib_change"]]"""),
        ("""            a3.text(gi * 4 + 1, -0.06, lab_, fontsize=5.3, ha="center", va="top")""",
         """            a3.text(gi * 4 + 1, -0.28, lab_, fontsize=5.3, ha="center", va="top")"""),
        ("""        a3.set_ylim(-0.12, 0.45); a3.set_xlim(-0.8, 6.8)""", """        a3.set_ylim(-0.55, 2.2); a3.set_xlim(-0.8, 6.8)"""),
        ("""        for j, (lab_, col) in enumerate((("actual", INK2), ("PET only", PET_COL), ("P only", P_COL))):
            a3.text(6.9, 0.42 - j * 0.065, lab_, fontsize=5.2, color=INK, ha="right", va="center")
            a3.add_patch(Rectangle((6.9 - len(lab_) * 0.2 - 0.95, 0.42 - j * 0.065 - 0.02), 0.6, 0.04,
                                   color=col, clip_on=False))""",
         """        for j, (lab_, col) in enumerate((("actual", INK2), ("PET change", PET_COL), ("P change", P_COL))):
            a3.text(6.9, 2.05 - j * 0.32, lab_, fontsize=5.2, color=INK, ha="right", va="center")
            a3.add_patch(Rectangle((6.9 - len(lab_) * 0.2 - 0.95, 2.05 - j * 0.32 - 0.1), 0.6, 0.2,
                                   color=col, clip_on=False))"""),
        ("""        chg0 = np.nan_to_num(F["compound_change"].values)
        pop = np.nan_to_num(F["pop2024"].values)
        dE = (chg0 * pop)[:720].reshape(180, 4, 360, 4).sum((1, 3)) / 1e3
""", """        dE = np.nan_to_num(_REV_DE1)
"""),
    ])
    return f()


# ------------------------------------------------------------------------------------------------ SI
def figS_drift():
    d = pd.read_csv(DR / "audit/era5_minus_gauge_annual.csv", index_col=0)
    t = pd.read_csv(DR / "audit/era5_minus_gauge_tests.csv")
    yrs = d.index.values
    cru = t[(t.gauge == "CRU") & (t.unit.str.len() <= 4)].sort_values("change").head(6)
    with plt.rc_context(RC):
        H = 62.0
        fig = _fig(W2, H)
        ax = _ax(fig, 14.0, 10.0, 80.0, H - 16.0)
        for g, col in (("CRU", "#4a3aa7"), ("GPCC", "#1baf7a")):
            y = d[f"{g}|land (all cells)"].values
            ax.plot(yrs, y, color=col, lw=0.9, label=f"ERA5 minus {g if g == 'GPCC' else 'CRU TS'}")
            r = t[(t.gauge == g) & (t.unit == "land (all cells)")].iloc[0]
            ax.plot([1979, 1995], [r.offset_1979_1995] * 2, color=col, lw=1.6, solid_capstyle="butt")
            end = 2020 if g == "GPCC" else 2025
            ax.plot([2003, end], [r.offset_2003_end] * 2, color=col, lw=1.6, solid_capstyle="butt")
            ax.text(end + 0.5, r.offset_2003_end, f"{r.change:+.1f}".replace("-", "−"), fontsize=5.4, color=col, va="center")
        ax.axhline(0, color=AXIS, lw=0.5)
        ax.set_xlim(1950, 2030); ax.set_xticks(np.arange(1950, 2030, 10))
        ax.set_ylabel("ERA5 minus gauge land precipitation\n(% of the gauge mean)")
        ax.set_xlabel("Year")
        _style_xy(ax)
        ax.legend(loc="upper right", fontsize=5.4)
        plabel(ax, "a", dx=-28)
        axb = _ax(fig, 112.0, 10.0, 44.0, H - 16.0)
        cols = ["#b2182b", "#d6604d", "#e3833b", "#8a6d3b", "#4a3aa7", "#2a78d6"]
        for (_, r), col in zip(cru.iterrows(), cols):
            y = pd.Series(d[f"CRU|{r.unit}"].values, index=yrs).rolling(5, center=True, min_periods=3).mean()
            axb.plot(yrs, y.values, color=col, lw=0.9, label=f"{r.unit} ({r.change:+.0f} points)".replace("-", "−"))
        axb.axhline(0, color=AXIS, lw=0.5)
        axb.set_xlim(1950, 2026); axb.set_xticks(np.arange(1950, 2030, 25))
        axb.set_ylabel("ERA5 minus CRU TS (%, 5-yr mean)")
        axb.set_xlabel("Year")
        _style_xy(axb)
        axb.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=5.0, title="Largest drift,\n1979–1995 to\n2003–2025",
                   title_fontsize=5.0, alignment="left")
        plabel(axb, "b", dx=-28)
        return save(fig, "figS_era5_gauge_drift", "figS_era5_gauge_drift")


def figS_convergence():
    s1 = S1()
    c = s1[(s1.kind == "AR6") & (s1["var"] == "compound")].set_index("unit")
    dch = s1[(s1.kind == "AR6") & (s1["var"] == "drought")].set_index("unit")["change"]
    e, l = c["early"], c["late"]
    with plt.rc_context(RC):
        fig = _fig(W1, 82)
        ax = _ax(fig, 12.0, 10.0, 70.0, 66.0)
        lv = [-1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5]
        cmap, norm = binned(lv, DIV, center=0, vmax=2.6, extend="neither")
        ax.plot([0, 2.8], [0, 2.8], color=MUTED, lw=0.6, zorder=1)
        ax.text(2.55, 2.42, "1:1", fontsize=5.3, color=MUTED, rotation=45, ha="center")
        sc = ax.scatter(e, l, s=12, c=dch.loc[e.index], cmap=cmap, norm=norm, edgecolors=INK2, linewidths=0.3, zorder=3)
        offs = {"NEAF": (3, 3), "SAH": (3, -2)}
        for ab in ("SAH", "NEAF", "SEAF", "ARP", "MDG", "NES", "SAS", "CNA", "SAU"):
            ax.annotate(ab, (e[ab], l[ab]), xytext=offs.get(ab, (3, 0)), textcoords="offset points", fontsize=4.8,
                        color=INK2, va="center")
        ax.set_xlim(0, 2.8); ax.set_ylim(0, 2.8); ax.set_aspect("equal")
        ax.set_xlabel(f"1950–1979 mean ({UNIT_C})"); ax.set_ylabel(f"1996–2025 mean ({UNIT_C})")
        _style_xy(ax, grid_y=True, grid_x=True)
        r = np.corrcoef(e, l)[0, 1]
        ax.text(0.03, 0.97, f"r = {r:.2f}\nCV {e.std(ddof=0) / e.mean():.2f} → {l.std(ddof=0) / l.mean():.2f}",
                transform=ax.transAxes, fontsize=5.6, va="top", linespacing=1.2)
        cb = cbar(fig, sc, 60.0, 16.0, 1.6, 26.0, "Drought-month\nchange", ticks=lv, orient="vertical")
        cb.ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
        return save(fig, "figS_convergence", "figS_convergence")


def figS_desert_series():
    meta = {m["letter"]: m for m in json.loads((nf.CACHE / "patches.json").read_text())}
    name2L = {m["name"]: L for L, m in meta.items()}
    s1 = S1()
    s1 = s1[(s1.kind == "desert") & (s1["var"] == "compound")].copy()
    s1["L"] = s1.unit.map(name2L)
    ps = s1.set_index("L")
    P = pd.read_csv(nf.CACHE / "patch_series.csv", index_col=0)
    order = ps.sort_values("change", ascending=False).index.tolist()
    with plt.rc_context(RC):
        H = 100.0
        fig = _fig(W2, H)
        ncol, nrow = 5, 3
        pw, ph, gx, gy = 29.5, 22.0, 5.2, 9.0
        x0, y0 = 11.0, 8.0
        for k, L in enumerate(order):
            r, c = divmod(k, ncol)
            ax = _ax(fig, x0 + c * (pw + gx), y0 + (nrow - 1 - r) * (ph + gy), pw, ph)
            _rev_panel(ax, P[L].values, "compound", 7.0, [0, 3.5, 7], change=ps.loc[L, "change"],
                       sig=ps.loc[L, "p_change"] < 0.05, title=f"{L}  {meta[L]['name']}", show_x=(r == nrow - 1), big=True)
            if c == 0:
                ax.set_ylabel(f"Compound\n({UNIT_C})", fontsize=5.6)
        return save(fig, "figS_desert_series", "figS_desert_series")


def figS_sampling():
    """Supplementary Fig. 1 (2027-01-01): the record from all 24 hourly values (this study) against the record from four
    synoptic hours a day, on every land cell (sampling/sampling_full_grid.py): change between 1950-1979 and
    1996-2025 in the 44 AR6 regions, and the land-mean compound series with its two period means."""
    T = pd.read_csv(DR / "text_checks/sampling_full_units.csv"); S = pd.read_csv(DR / "text_checks/sampling_full_series.csv", index_col=0)
    ai = table("regional_stats").set_index("abbrev")["area_weighted_log_mean_ai"]
    R = T[T.unit.str.startswith("AR6:")].assign(unit=lambda d: d.unit.str[4:])
    R = R[R.unit.isin(ai.index)]; assert R.unit.nunique() == 44
    with plt.rc_context(RC):
        fig = _fig(W2, 46.0)
        for k, v in enumerate(("compound", "heat", "drought")):
            ax = _ax(fig, 12.0 + k * 38.0, 8.0, 30.0, 30.0)
            q = R[R["var"] == v].pivot(index="unit", columns="data", values="change"); x, y = q["24h"], q["6h"]
            lo = min(x.min(), y.min()) - 0.1; hi = max(x.max(), y.max()) + 0.1
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.6, zorder=1)
            cl = np.digitize(ai.reindex(q.index).values, AI_EDGES[1:-1])
            for i in range(5):
                ax.scatter(x[cl == i], y[cl == i], s=8, color=AI_COLS[i], edgecolors="white", linewidths=0.3, zorder=2, label=AI_LABELS[i])
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
            ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num)); ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(_num))
            _style_xy(ax, grid_y=True, grid_x=True)
            ax.text(0.04, 0.96, f"{VAR_NAME[v]}\nr = {np.corrcoef(x, y)[0, 1]:.2f}", transform=ax.transAxes, va="top", fontsize=5.6, linespacing=1.15)
            ax.set_xlabel(f"Change, this study ({UNIT_M})", fontsize=5.6)
            if k == 0:
                ax.set_ylabel(f"Change, 4 hours a day\n({UNIT_M})", fontsize=5.6)
                ax.legend(loc="lower right", fontsize=4.8, handletextpad=0.1, borderaxespad=0.0)
            plabel(ax, "abc"[k], dx=-24 if k == 0 else -12, dy=2)
        ax = _ax(fig, 132.0, 8.0, 48.0, 30.0)
        for tag, col, lab in (("24h", P_COL, "All 24 hours (this study)"), ("6h", PET_COL, "00/06/12/18 UTC")):
            s_ = S[f"compound_{tag}"].values; st = RS.period_diff(s_, YEARS, EARLY, LATE)
            ax.plot(YEARS, s_, color=col, lw=0.8, label=f"{lab} ({_fmt(st['diff'], sign=True)})")
            for (a, b), m in ((EARLY, st["early_mean"]), (LATE, st["late_mean"])):
                ax.plot([a, b], [m, m], color=col, lw=1.2, alpha=0.8, solid_capstyle="butt")
        ax.set_xlim(1950, 2025); ax.set_xticks([1950, 1970, 1990, 2010]); ax.set_ylabel(f"Compound ({UNIT_C})", fontsize=5.6)
        _style_xy(ax); ax.legend(loc="upper left", fontsize=5.0, title=f"Land mean; change ({UNIT_C})", title_fontsize=5.0, alignment="left")
        plabel(ax, "d", dx=-22, dy=2)
        return save(fig, "figS_sampling", "figS_sampling")


def build(names=None):
    reg = {"fig1": fig1, "fig2": fig2, "fig3": fig3, "fig4": lambda: fig_ring("compound", "fig4_ring_compound"),
           "fig5": fig5, "fig6": fig6, "fig7": fig7,
           "S_drift": figS_drift, "S_conv": figS_convergence, "S_desert": figS_desert_series, "S_sampling": figS_sampling,
           "S_heat": lambda: fig_ring("heat", "figS_ring_heat"),
           "S_drought": lambda: fig_ring("drought", "figS_ring_drought")}
    out = []
    for k, f in reg.items():
        if names is None or k in names:
            out.append(f())
            print("  wrote", out[-1], flush=True)
    return out


if __name__ == "__main__":
    build(sys.argv[1:] or None)
