"""Numbers quoted in Methods, Results (variance shares, P(drought | heatwave)) and Supplementary Note 1 that no other script writes
(2027-01-01). Argument: path of an era5_land.npz and of an exp_*.npz with monthly flags; default = the 24-hour record.
Checked by reproducing the submitted values from the 6-hourly files."""
import sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R / "src"), str(R)]
from chd import spei as S
a = sys.argv[1:] or [str(R / "analysis_data/cache/era5_land.npz"), str(R / "analysis_data/h24/exp_all24_monthlyPET.npz")]
E, F = np.load(a[0]), np.load(a[1]); ai = E["ai"]; w = np.cos(np.deg2rad(E["lat"][E["cell"] // 1440])); w /= w.sum()
P, PET = E["P"].astype(np.float64), E["PET"].astype(np.float64); N = ai.size; rp, re, sd, sk = (np.full((12, N), np.nan) for _ in range(4))
for m in range(12):
    p, e = P[m::12], PET[m::12]; d = p - e; z = lambda x: (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), np.nan)
    rp[m], re[m] = (z(p) * z(d)).mean(0) ** 2, (z(e) * z(d)).mean(0) ** 2; sd[m] = e.std(0) / np.where(p.std(0) > 0, p.std(0), np.nan)
    xi, al, k, l2 = S._glo_params(*S._pwm(np.sort(d, axis=0))); sk[m] = k > 0                      # GLO k = -L-skewness: k > 0 is negative skew
def med(x, W): o = np.argsort(x); o = o[np.isfinite(x[o])]; c = np.cumsum(W[o]); return x[o][np.searchsorted(c, c[-1] / 2)]
h, dr = F["heat_m"], F["drought_m"]
for l, m in (("hyper-arid", ai < .05), ("drylands", ai < .65), ("humid", ai >= .65)):
    W = w[m] / w[m].sum(); q = lambda x: np.nansum(np.nanmean(x[:, m], 0) * W)
    s = med(np.nanmedian(sd[:, m], 0), W); r = ((h & dr)[:, m].sum(0) @ W / (h[:, m].sum(0) @ W)) / ((dr & ~h)[:, m].sum(0) @ W / ((~h)[:, m].sum(0) @ W))
    print(f"{l}: variance of D explained by P {100 * q(rp):.1f}%, by PET {100 * q(re):.1f}%; sd(PET)/sd(P) {s:.2f} (inverse {1 / s:.2f}); P(drought|heat)/P(drought|no heat) {r:.2f}")
print(f"negatively skewed land calendar-months: {100 * np.mean(sk, 0) @ w:.1f}%; drought share of land months {100 * dr.mean(0) @ w:.2f}%")
print(f"heat-only {12 * (h & ~dr).mean(0) @ w:.2f}/yr, drought-only {12 * (dr & ~h).mean(0) @ w:.2f}/yr; P(h|h) {((h[1:] & h[:-1]).sum(0) @ w) / (h[:-1].sum(0) @ w):.3f} (unconditional {h.mean(0) @ w:.3f}); "
      f"P(d|d) {((dr[1:] & dr[:-1]).sum(0) @ w) / (dr[:-1].sum(0) @ w):.3f} ({dr.mean(0) @ w:.3f})")
