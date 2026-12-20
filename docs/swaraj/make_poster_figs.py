#!/usr/bin/env python3
"""Poster copies of fig_pareto_sw and fig_storage_breakdown, set in the poster font.

Runs the unchanged plotting code in beacon_sw/plot_results.py on the same data; only
the font (Source Sans Pro, as in poster.tex) and the figure scale (0.85, so labels print
larger on A0) differ. Output goes to docs/swaraj/figures/*_poster.{pdf,png}; the shared
figures/ directory is never written.

    python docs/swaraj/make_poster_figs.py --font-dir <folder with SourceSansPro-*.otf>
"""
import argparse
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "figures")
SCALE = 0.85

ap = argparse.ArgumentParser()
ap.add_argument("--font-dir", required=True)
args = ap.parse_args()

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)  # plot_results reads results/ relative to the repo root

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.figure import Figure
import beacon_sw.plot_results as pr

fonts = glob.glob(os.path.join(args.font_dir, "SourceSansPro-*.otf"))
if not fonts:
    sys.exit(f"No SourceSansPro-*.otf in {args.font_dir}")
for f in fonts:
    font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Source Sans Pro"],
                     "mathtext.fontset": "custom", "mathtext.rm": "Source Sans Pro",
                     "pdf.fonttype": 42})

_subplots = plt.subplots
def _scaled_subplots(*a, **k):
    if "figsize" in k:
        w, h = k["figsize"]
        k["figsize"] = (w * SCALE, h * SCALE)
    return _subplots(*a, **k)
pr.plt.subplots = _scaled_subplots

_savefig = Figure.savefig
def _redirect(self, fname, *a, **k):
    stem, ext = os.path.splitext(os.path.basename(str(fname)))
    return _savefig(self, os.path.join(OUT, f"{stem}_poster{ext}"), *a, **k)
Figure.savefig = _redirect

os.makedirs(OUT, exist_ok=True)
pr.plot_pareto_frontier()
pr.plot_storage_breakdown()
