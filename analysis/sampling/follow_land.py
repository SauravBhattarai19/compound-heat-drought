"""Copy the land cells of each finished 24-hour L1 month to NVMe while the build runs (page cache is still warm)."""
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, xarray as xr
import common as K
from chd import daily24 as D

CELL = np.load(K.DR / "cache/era5_land.npz")["cell"]


def one(job):
    g, y, m = job
    ds = xr.open_zarr(D.store(g, y, m))
    for v in K.VARS[g]:
        f = K.land_file(v, y, m)
        if not f.exists():
            f.parent.mkdir(parents=True, exist_ok=True)
            a = ds[v].values.reshape(ds.sizes["time"], -1)[:, CELL]
            np.save(f.with_suffix(".tmp.npy"), a); f.with_suffix(".tmp.npy").rename(f)


if __name__ == "__main__":
    todo = [(g, y, m) for g in D.GROUPS for y, m in K.YM if not all(K.land_file(v, y, m).exists() for v in K.VARS[g])]
    with ProcessPoolExecutor(4) as ex:
        while todo:
            ready = [j for j in todo if D.io.already_done(D.store(*j))]
            list(ex.map(one, ready)); todo = [j for j in todo if j not in set(ready)]
            print(time.strftime("%H:%M"), "copied", len(ready), "left", len(todo), flush=True)
            if todo: time.sleep(60)
    print("ALL DONE", flush=True)
