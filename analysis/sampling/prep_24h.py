"""Monthly 24-hour inputs on land cells: python prep_24h.py {heat|P|PET}  -> analysis_data/h24/{heat,P,PET}.npz
PET.npz: `daily` = sum of daily ET0 (submitted method); `monthly` = ET0 from monthly-mean inputs x days, with the
FAO-56 eq. 43 soil heat flux G_i = 0.07 (T_i+1 - T_i-1) (one-sided eq. 44, 0.14 (T_i - T_i-1), at the record ends)."""
import calendar, sys, time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np
import common as K
V = ("tasmax", "tasmin", "rs", "rl", "u2", "ea", "ps")
ld = lambda v, ym: np.load(K.land_file(v, *ym))


def pet_month(ym):
    d = {v: ld(v, ym) for v in V}
    return K.et0(**d).sum(0).astype(np.float32), {v: d[v].mean(0, dtype=np.float64).astype(np.float32) for v in V}


if __name__ == "__main__":
    what, t0 = sys.argv[1], time.time(); nd = np.array([calendar.monthrange(*ym)[1] for ym in K.YM]); off = np.r_[0, nd.cumsum()]
    if what == "heat":
        n = ld("tasmax", K.YM[0]).shape[1]; tx = np.empty((off[-1], n), np.float32)
        def f(i): tx[off[i]:off[i + 1]] = ld("tasmax", K.YM[i])
        with ThreadPoolExecutor(12) as ex: list(ex.map(f, range(912)))
        assert np.isfinite(tx[::97]).all()
        days, t90 = K.heat_months(tx, np.datetime64("1950-01-01") + np.arange(off[-1]))
        ann = np.stack([tx[off[12 * i]:off[12 * i + 12]].mean(0) for i in range(76)])
        np.savez(K.OUT / "heat.npz", heat=days > 0, hw_days=days, t90=t90, tmax_annual=ann)
    elif what == "P":
        with ThreadPoolExecutor(12) as ex: P = np.stack(list(ex.map(lambda ym: ld("pr", ym).sum(0), K.YM)))
        np.savez(K.OUT / "P.npz", P=P)
    else:
        with ProcessPoolExecutor(12) as ex: r = list(ex.map(pet_month, K.YM, chunksize=4))
        M = {v: np.stack([x[1][v] for x in r]) for v in V}; T = (M["tasmax"] + M["tasmin"]) / 2
        G = np.empty_like(T); G[1:-1] = 0.07 * (T[2:] - T[:-2]); G[0] = 0.14 * (T[1] - T[0]); G[-1] = 0.14 * (T[-1] - T[-2])
        np.savez(K.OUT / "PET.npz", daily=np.stack([x[0] for x in r]), monthly=(K.et0(**M, G=G) * nd[:, None]).astype(np.float32),
                 **{"mean_" + v: M[v] for v in V})
    print(what, "saved %.0fs" % (time.time() - t0))
