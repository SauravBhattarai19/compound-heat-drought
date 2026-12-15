#!/usr/bin/env python3
"""Draw every figure of the paper into figures/paper_R1/ (PDF; PNG and PDF copies in figures/manuscript/nature_R1/).

Needs the archived results (README, "Reproduce A"). Names: fig1 ... fig7; S_sampling (Supplementary Fig. 1),
S_mean (2), S_drift (3), S_conv (4), S_heat (5), S_drought (6), S_desert (7), S_enso (8).

    python scripts/14_paper_figures.py              # all
    python scripts/14_paper_figures.py fig2 S_enso   # some
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from chd import revision_figures as rf  # noqa: E402

UNCHANGED = ["S_mean", "S_enso"]          # Supplementary Figs 2 and 8 did not change in the revision
names = sys.argv[1:]
rev = [n for n in names if n not in UNCHANGED]
if not names or rev:
    rf.build(rev or None)
if not names or any(n in UNCHANGED for n in names):
    rf.nf.build_figures([n for n in UNCHANGED if not names or n in names])
print("figures in", rf.nf.PAPER_FIGDIR)
