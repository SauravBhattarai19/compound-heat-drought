"""Shared helpers for analysis H (ERA5-free compound record on the Berkeley Earth 1-deg grid).

- 1-deg grid = Berkeley Earth TMAX grid (centres at x.5). A 1-deg cell [x, x+1] covers ERA5 0.25-deg
  cells centred at x, x+.25, x+.5, x+.75, x+1, the two edge cells only half -> separable stencil
  weights [0.5, 1, 1, 1, 0.5] per axis (exactly area-conservative, x cos(lat) for latitude rows).
- Heatwave months follow the pipeline exactly (thresholds.py / heatwave.py): T90 = 90th percentile
  (linear interpolation between order statistics) of daily Tmax in a +-15-day window around each
  pandas day-of-year (1..366), baseline 1961-1990; hot day = Tmax > T90(doy); heatwave = run of
  >= 3 hot days; a month is a heatwave month if it contains >= 1 heatwave day.
  Only difference: missing days (NaN) are skipped in the percentile and count as not hot
  (they break runs), so the code also works on the gappy Berkeley field.
"""
import numpy as np
import pandas as pd
from numba import njit, prange

HW_PCT, HW_WIN, HW_MIN = 90.0, 15, 3
N_DOY = 366
STENCIL = np.array([0.5, 1, 1, 1, 0.5])


def window_indices(doy, window=HW_WIN):
    by = {d: np.where(doy == d)[0] for d in range(1, N_DOY + 1)}
    lists = []
    for d in range(1, N_DOY + 1):
        offs = ((np.arange(-window, window + 1) + d - 1) % N_DOY) + 1
        lists.append(np.concatenate([by[o] for o in offs]))
    W = max(len(x) for x in lists)
    widx = np.zeros((N_DOY, W), np.int64)
    cnt = np.zeros(N_DOY, np.int64)
    for i, x in enumerate(lists):
        widx[i, :x.size] = x
        cnt[i] = x.size
    return widx, cnt


@njit(parallel=True, cache=True)
def _pct_nan_kernel(tx, widx, wcount, pct):
    """NaN-aware version of thresholds._percentile_kernel (identical when no NaN)."""
    T, P = tx.shape
    out = np.full((widx.shape[0], P), np.nan, np.float32)
    q = pct / 100.0
    for d in range(widx.shape[0]):
        n0 = wcount[d]
        for p in prange(P):
            buf = np.empty(n0, np.float32)
            n = 0
            for k in range(n0):
                v = tx[widx[d, k], p]
                if not np.isnan(v):
                    buf[n] = v
                    n += 1
            if n < 0.9 * n0:          # require >= 90% of the window sample
                continue
            b = np.sort(buf[:n])
            rank = q * (n - 1)
            lo = int(rank)
            frac = rank - lo
            out[d, p] = b[lo] * (1.0 - frac) + b[lo + 1] * frac if lo + 1 < n else b[lo]
    return out


@njit(parallel=True, cache=True)
def _monthly_hw(tx, t90, doy, min_dur, day_to_mon, n_months):
    T, P = tx.shape
    hw_days = np.zeros((n_months, P), np.int16)
    for p in prange(P):
        t = 0
        while t < T:
            if tx[t, p] > t90[doy[t] - 1, p]:      # NaN compares False -> not hot
                j = t
                while j < T and tx[j, p] > t90[doy[j] - 1, p]:
                    j += 1
                if (j - t) >= min_dur:
                    for k in range(t, j):
                        hw_days[day_to_mon[k], p] += 1
                t = j
            else:
                t += 1
    return hw_days


def heat_months(tx, times, base=(1961, 1990)):
    """tx (T, P) float32 daily Tmax, times datetime64 (T,) -> (n_months, P) bool heatwave month,
    month-start index, and T90 (366, P)."""
    ti = pd.DatetimeIndex(times)
    doy = ti.dayofyear.values.astype(np.int64)
    kb = (ti.year >= base[0]) & (ti.year <= base[1])
    widx, cnt = window_indices(doy[kb])
    t90 = _pct_nan_kernel(np.ascontiguousarray(tx[kb]), widx, cnt, HW_PCT)
    ym = ti.year.values.astype(np.int64) * 12 + ti.month.values - 1
    uniq = np.unique(ym)
    d2m = np.searchsorted(uniq, ym).astype(np.int64)
    hwd = _monthly_hw(np.ascontiguousarray(tx), np.ascontiguousarray(t90), doy, HW_MIN, d2m, len(uniq))
    months = pd.to_datetime([f"{u // 12}-{u % 12 + 1:02d}-01" for u in uniq])
    return hwd > 0, months, t90


def stencil_rows_cols(lat1, lon1, lat25, lon25):
    """Index arrays of the 5 ERA5 rows/cols (and weights) for every 1-deg centre."""
    ri = np.rint((lat25[0] - lat1) / (lat25[0] - lat25[1])).astype(int)       # ERA5 row of centre
    ci = np.rint((lon1 - lon25[0]) / (lon25[1] - lon25[0])).astype(int)
    R = ri[:, None] + np.arange(-2, 3)[None]
    Cc = (ci[:, None] + np.arange(-2, 3)[None]) % lon25.size
    return np.clip(R, 0, lat25.size - 1), Cc


def to_1deg(field, R, Cc, lat25, mask25=None):
    """field (..., 721, 1440) -> (..., n1lat, n1lon) area-weighted stencil mean (NaN-aware).
    mask25: optional bool (721,1440); cells outside are ignored (e.g. ocean)."""
    wlat = STENCIL[None, :] * np.cos(np.deg2rad(lat25[R]))                       # (n1lat, 5)
    f = field if mask25 is None else np.where(mask25, field, np.nan)
    sub = f[..., R, :]                                                           # (..., n1lat, 5, 1440)
    sub = sub[..., Cc]                                                           # (..., n1lat, 5, n1lon, 5)
    w = wlat[:, :, None, None] * STENCIL[None, None, None, :]
    w = np.broadcast_to(w, sub.shape)
    ok = np.isfinite(sub)
    num = np.where(ok, sub, 0.0) * w
    den = np.where(ok, w, 0.0)
    s_den = den.sum(axis=(-3, -1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num.sum(axis=(-3, -1)) / s_den, s_den / w.sum(axis=(-3, -1))
