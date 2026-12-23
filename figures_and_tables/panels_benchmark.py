"""
panels_benchmark.py — integration benchmarking across the hyperparameter grid (Figure 2i, j).

Built from results/integration_benchmark/summary_all_runs.csv: one row per configuration with the scib-metrics scores
of the scANVI latent space (columns hidden, layers, latent, bio, batch, total), collected from the benchmarker_*.csv
files of step 06.
"""

import numpy as np
import pandas as pd

from plotting import (COL_X, COL_W, COL_G, COL_W3, COL_INSET, DIM, SURF, INK, SEC, GRID,
                      F_AXLAB, F_ANNOT, F_SMALL, style, panel_title)

SUMMARY = "results/integration_benchmark/summary_all_runs.csv"
ACC = "#2a78d6"                                    # selected model
SEL = dict(hidden=256, layers=2, latent=40)


def load():
    s = pd.read_csv(SUMMARY).sort_values("total", ascending=False).reset_index(drop=True)
    sel = (s.hidden.eq(SEL["hidden"]) & s.layers.eq(SEL["layers"]) & s.latent.eq(SEL["latent"])).values
    assert sel.sum() == 1 and sel[0], "selected model should be the top-scoring configuration"
    return s, sel


def add_axes(fig, H, base=0.0):
    """The column grid of the overview panels: the first panel spans columns 1-2, the second sits in column 3 like panel f.
    `base` lifts the row by that many inches."""
    y0, h = (base + 0.65) / H, 3.05 / H
    axa = fig.add_axes([COL_X[0], y0, 2 * COL_W + COL_G, h])
    axb = fig.add_axes([COL_X[2] + COL_INSET, y0, COL_W3 - COL_INSET, h])
    for ax in (axa, axb):
        style(ax)
    return axa, axb


def draw_panels(axa, axb, s, sel, letters=("a", "b")):

    # ── a  aggregate score per configuration ──────────────────────────────────────────────
    y = np.arange(len(s))[::-1]
    lo = 0.58
    cols = np.where(sel, ACC, DIM)
    axa.hlines(y, lo, s.total, color=np.where(sel, ACC, GRID), lw=np.where(sel, 2.2, 1.8), zorder=2)
    axa.scatter(s.total, y, s=np.where(sel, 90, 38), c=cols, edgecolor=SURF, lw=1.0, zorder=3)
    labels = [f"{h} · {l} · {z}" for h, l, z in zip(s.hidden, s.layers, s.latent)]
    axa.set_yticks(y); axa.set_yticklabels(labels, fontsize=F_SMALL)
    axa.get_yticklabels()[0].set_fontweight("600")
    axa.set_xlim(lo, 0.634); axa.set_ylim(-0.7, len(s) - 0.3)
    axa.set_xticks([0.58, 0.59, 0.60, 0.61, 0.62])
    axa.set_xlabel("Aggregate score", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axa.set_ylabel("Hidden · layers · latent", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axa.xaxis.grid(True, color=GRID, lw=0.8)
    axa.annotate("selected", (s.total[0], y[0]), xytext=(9, 0), textcoords="offset points",
                 ha="left", va="center", fontsize=F_ANNOT, color=INK, zorder=5)
    panel_title(axa, letters[0], "Aggregate score per configuration")

    # ── b  bio conservation against batch correction ──────────────────────────────────────
    axb.scatter(s.batch[~sel], s.bio[~sel], s=40, c=DIM, edgecolor=SURF, lw=1.0, zorder=2)
    axb.scatter(s.batch[sel], s.bio[sel], s=90, c=ACC, edgecolor=SURF, lw=1.2, zorder=3)
    axb.annotate("selected", (s.batch[0], s.bio[0]), xytext=(-8, 0),
                 textcoords="offset points", ha="right", va="center", fontsize=F_ANNOT, color=INK,
                 zorder=5)
    axb.set_xlabel("Batch correction", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axb.set_ylabel("Bio conservation", fontsize=F_AXLAB, color=SEC, labelpad=6)
    pad = 0.004
    axb.set_xlim(s.batch.min() - pad, s.batch.max() + pad)
    axb.set_ylim(s.bio.min() - pad, s.bio.max() + 2 * pad)
    axb.grid(True, color=GRID, lw=0.8)
    panel_title(axb, letters[1], "Bio vs batch score")
