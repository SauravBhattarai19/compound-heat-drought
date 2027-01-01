#!/usr/bin/env python3
"""24-hour version: the pipeline tables and the figure cache that the paper's figures read (L2-L6 stores needed).
usage: 11_tables_and_cache.py aridity|tables|decomp|enso|cache"""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R)]
from chd import manuscript_figures as mf, nature_figures as nf, drylands
t0 = time.time(); w = sys.argv[1]
if w == "aridity": drylands.aridity_index(recompute=not drylands.ARIDITY_NC.exists())
elif w == "cache": nf.build_cache(force=True)
else:
    ctx = mf._Ctx()
    for f in {"tables": (mf.export_result_tables, mf.export_global_stats), "decomp": (mf.export_aridity_driver_decomposition,),
              "enso": (mf.export_enso_table, mf.export_onset_null_table)}[w]:
        print(f.__name__, f(ctx), f"{time.time() - t0:.0f}s", flush=True)
print(w, f"done {time.time() - t0:.0f}s", flush=True)
