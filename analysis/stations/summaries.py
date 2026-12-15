"""Station summaries cited in FINDINGS.md (run after station_heat.py and station_precip.py).

1. Parser sanity check (Phoenix, New Delhi, Madrid) and screen-threshold sensitivity (station counts).
2. Heat: change-based agreement by network (US cooperative USC / US first-order USW / non-US) and by
   country; non-US by aridity class. (Change-based because Theil-Sen trends of sparse annual counts
   are often exactly 0, which penalises sign agreement.)
3. Precipitation/drought/compound by well-observed region (2.5-deg box means, cos-lat weighted).
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "analysis_data" / "stations"
d = np.load(ROOT / "analysis_data/ghcnd/ghcnd_daily_1951_2023.npz")
t = pd.DatetimeIndex(d["times"]); tx = d["tmax"]; ids = list(d["tmax_ids"])
for sid in ["USW00023183", "IN022021900", "SPE00120287"]:
    if sid in ids:
        x = tx[:, ids.index(sid)]
        print(sid, f"valid {np.isfinite(x).mean():.2f} Jul {np.nanmean(x[t.month == 7]):.1f} Jan {np.nanmean(x[t.month == 1]):.1f} max {np.nanmax(x):.1f}")
yrs = t.year
UY = np.arange(1961, 2024)
base = (yrs >= 1961) & (yrs <= 1990)
for thr in (0.8, 0.9):
    yo = np.stack([np.isfinite(tx[yrs == y]).mean(0) >= thr for y in UY])
    okb = np.isfinite(tx[base]).mean(0) >= 0.9
    for fy in (0.8, 0.9):
        keep = okb & (yo.mean(0) >= fy) & (yo[:30].mean(0) >= fy) & (yo[-30:].mean(0) >= fy)
        print(f"TMAX screen: year-complete>={thr}, years>={fy}: {keep.sum()} (non-US {(keep & ~pd.Series(ids).str.startswith('US').values).sum()})")

h = pd.read_csv(S / "heat_stations.csv").dropna(subset=["ch_st", "ch_e5"])
h["net"] = np.where(h.id.str.startswith("USC"), "USC", np.where(h.id.str.startswith("USW"), "USW",
                    np.where(h.id.str.startswith("US"), "US-other", "non-US")))
for name, s in [("all", h)] + list(h.groupby("net")):
    print(f"{name:8s} n={len(s):4d} change st {s.ch_st.mean():.2f} e5 {s.ch_e5.mean():.2f} be {s.ch_be.mean():.2f} | st>0 {np.mean(s.ch_st > 0):.3f} "
          f"e5>0 {np.mean(s.ch_e5 > 0):.3f} same sign {np.mean(np.sign(s.ch_st) == np.sign(s.ch_e5)):.3f} | trend79 st {s.tr_st.mean():.2f} e5 {s.tr_e5.mean():.2f} be {s.tr_be.mean():.2f}")
for c in ["RS", "CA", "AS", "CH", "SP", "GM", "JA", "KZ"]:
    s = h[h.id.str[:2] == c]
    if len(s) >= 5:
        print(f"  {c} n={len(s)} trend79 st {s.tr_st.mean():.2f} e5 {s.tr_e5.mean():.2f} be {s.tr_be.mean():.2f} same-sign(change) {np.mean(np.sign(s.ch_st) == np.sign(s.ch_e5)):.2f}")
print(h[h.net == "non-US"].groupby("cls")[["ch_st", "ch_e5", "ch_be", "tr_st", "tr_e5", "tr_be"]].agg(["mean", "count"]).round(2).to_string())

p = pd.read_csv(S / "precip_stations.csv"); p = p[p.near]


def box(sub, cols):
    b = sub.assign(by=np.floor(sub.lat / 2.5), bx=np.floor(sub.lon / 2.5)).groupby(["by", "bx"])[cols + ["lat"]].mean()
    w = np.cos(np.deg2rad(b.lat))
    return {c: float(np.average(b[c].dropna(), weights=w[b[c].notna()])) if b[c].notna().any() else np.nan for c in cols}


cols = ["Ptr80_st", "Ptr80_e5", "Dch_st", "Dch_e5", "Cch_st", "Cch_e5"]
AUS = ["NAU", "CAU", "EAU", "SAU"]
G = {"USA": p[p.us], "Australia (all)": p[p.ar6.isin(AUS)], "Australia drylands": p[p.ar6.isin(AUS) & (p.ai < 0.65)],
     "Europe (NEU,WCE,MED,EEU)": p[p.ar6.isin(["NEU", "WCE", "MED", "EEU"])], "Russia/Siberia": p[p.ar6.isin(["ESB", "WSB", "RFE", "RAR"])],
     "US drylands": p[p.us & (p.ai < 0.65)], "US humid": p[p.us & (p.ai >= 0.65)]}
rows = []
for k, s in G.items():
    r = box(s, cols); r.update(group=k, n=len(s), n_comp=int(s.Cch_st.notna().sum()), frac_P_e5_drier=float((s.Ptr80_e5 < s.Ptr80_st).mean()))
    rows.append(r)
pd.set_option("display.width", 220, "display.float_format", "{:.3g}".format)
print(pd.DataFrame(rows)[["group", "n", "n_comp", "Ptr80_st", "Ptr80_e5", "frac_P_e5_drier", "Dch_st", "Dch_e5", "Cch_st", "Cch_e5"]].to_string(index=False))
print("PRCP stations by AR6 region (non-US, screened):", p[~p.us].ar6.value_counts().head(25).to_dict())
