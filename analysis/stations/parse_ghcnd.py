"""C step 1: parse selected GHCN-Daily .dly files (TMAX, PRCP) into daily arrays, 1951-2023.

Values with a non-blank QFLAG (failed any NCEI quality check) are discarded; -9999 = missing.
TMAX: tenths of deg C -> deg C. PRCP: tenths of mm -> mm.
Output analysis_data/ghcnd/ghcnd_daily_1951_2023.npz: ids, lat, lon, times, tmax (T,S1), prcp (T,S2).
"""
from pathlib import Path
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
G = ROOT / "analysis_data" / "ghcnd"
Y0, Y1 = 1951, 2023
TIMES = pd.date_range(f"{Y0}-01-01", f"{Y1}-12-31", freq="D")
T = len(TIMES)
DAY0 = {(d.year, d.month): i for i, d in enumerate(TIMES) if d.day == 1}


def parse(sid):
    out = {"TMAX": np.full(T, np.nan, np.float32), "PRCP": np.full(T, np.nan, np.float32)}
    with open(G / "dly" / "ghcnd_all" / f"{sid}.dly") as f:
        for line in f:
            el = line[17:21]
            if el not in out:
                continue
            y, m = int(line[11:15]), int(line[15:17])
            if y < Y0 or y > Y1:
                continue
            i0 = DAY0[(y, m)]
            nd = pd.Timestamp(y, m, 1).days_in_month
            arr = out[el]
            for d in range(nd):
                s = 21 + 8 * d
                v = int(line[s:s + 5])
                q = line[s + 6]
                if v != -9999 and q == " ":
                    arr[i0 + d] = v / 10.0
    return sid, out


if __name__ == "__main__":
    ids = [l.strip().split("/")[1][:-4] for l in open(G / "selected_files.txt") if l.strip()]
    st = pd.read_fwf(G / "ghcnd-stations.txt", colspecs=[(0, 11), (12, 20), (21, 30), (31, 37), (41, 71)],
                     names=["id", "lat", "lon", "elev", "name"]).set_index("id")
    with Pool(48) as p:
        res = dict(p.map(parse, ids, chunksize=20))
    def stack(el, min_frac=0.5):
        keep = [s for s in ids if np.isfinite(res[s][el]).mean() >= min_frac]
        return keep, np.stack([res[s][el] for s in keep], 1)
    tid, tmax = stack("TMAX"); pid, prcp = stack("PRCP")
    np.savez(G / "ghcnd_daily_1951_2023.npz", times=TIMES.values,
             tmax_ids=np.array(tid), tmax=tmax, tmax_lat=st.loc[tid, "lat"].values, tmax_lon=st.loc[tid, "lon"].values,
             prcp_ids=np.array(pid), prcp=prcp, prcp_lat=st.loc[pid, "lat"].values, prcp_lon=st.loc[pid, "lon"].values)
    print("TMAX stations", len(tid), "PRCP stations", len(pid))
