"""Box-by-box robustness of the HadISDH vapour-pressure comparison (hadisdh_humidity.py must run first).
South Asian boxes (centres 7.5-32.5N, 67.5-92.5E): sign and median of ERA5 - HadISDH and CRU - HadISDH 1979-2024
trends per box; and the global distribution of ERA5 - HadISDH box trends. (2026-11-16)"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
b = pd.read_csv(ROOT / "analysis_data/south_asia/hadisdh_compare_boxes.csv")
s = b[(b.box_lat >= 7.5) & (b.box_lat <= 32.5) & (b.box_lon >= 67.5) & (b.box_lon <= 92.5)].copy()
s["d_era"] = s.ERA5_tr - s.HadISDH_tr; s["d_cru"] = s.CRU_tr - s.HadISDH_tr
print(s[["box_lat", "box_lon", "HadISDH_tr", "ERA5_tr", "CRU_tr", "d_era", "d_cru"]].round(3).sort_values(["box_lat", "box_lon"]).to_string(index=False))
print(f"South Asia: {len(s)} boxes; ERA5 > HadISDH in {(s.d_era > 0).sum()} (median {s.d_era.median():+.3f} hPa/decade); "
      f"CRU < HadISDH in {(s.d_cru < 0).sum()} (median {s.d_cru.median():+.3f})")
g = b.dropna().assign(d=lambda x: x.ERA5_tr - x.HadISDH_tr)
print(f"Global: {len(g)} boxes; median ERA5 - HadISDH {g.d.median():+.4f} hPa/decade, IQR {g.d.quantile(.25):+.3f} to {g.d.quantile(.75):+.3f}")
