#!/usr/bin/env python3
"""L3-L6 for the paper's single definition only (HW 1961-1990, SPEI-1..12 calibrated 1950-2025), 24-hour version.
usage: 03_paper_definition.py spei|heat|compound|trends"""
import sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R)]
import config as C
from chd import spei, thresholds, heatwave, compound, trends
B, K = C.HW_BASELINES["1961_1990"], C.SPEI_CALIB_PERIODS["1950_2025"]; t0 = time.time(); w = sys.argv[1]
if w == "spei": p = spei.build_spei(K)
if w == "heat": thresholds.t90_for_baseline(B); print(f"T90 {time.time() - t0:.0f}s", flush=True); p = heatwave.monthly_metrics_for_baseline(B)
if w == "compound": p = compound.build_compound(B, 1, K)
if w == "trends": p = [trends.build_trends(B, 1, v, K) for v in ("compound", "heat", "drought")]
print(w, "->", p, f"{time.time() - t0:.0f}s", flush=True)
