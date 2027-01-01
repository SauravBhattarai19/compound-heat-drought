#!/usr/bin/env python3
"""One L1 store per month that links to the 24-hour group stores (no data copied), so every stage that opens
C.daily_month_zarr(y, m) works unchanged."""
import json, os, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R)]
import config as C
from chd import daily24 as D

for y in range(C.YEAR_START, C.YEAR_END + 1):
    for m in range(1, 13):
        out = C.daily_month_zarr(y, m); out.mkdir(parents=True, exist_ok=True); root = None
        for g in D.GROUPS:
            src = D.store(g, y, m); z = json.loads((src / "zarr.json").read_text()); md = z["consolidated_metadata"]["metadata"]
            if root is None: root = z
            for k, v in md.items():
                if not (out / k).exists(): os.symlink(src / k, out / k)
                root["consolidated_metadata"]["metadata"].setdefault(k, v)
        (out / "zarr.json").write_text(json.dumps(root))
print("merged", len(list(C.DAILY_ZARR.glob("*.zarr"))))
