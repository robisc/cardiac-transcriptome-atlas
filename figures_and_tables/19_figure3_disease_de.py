#!/usr/bin/env python
"""
19_figure3_disease_de.py — Figure 3: differential expression of each diagnosis against healthy donors on donor pseudobulk.

a     genes changed per cell type and diagnosis (joint model of step 12; diagnoses that could only be compared pooled,
      without study adjustment, are set apart in grey)
b     size of the core disease signature per cell type
c, d  core signature of cardiomyocytes and of fibroblasts: the 15 most increased and the 15 most decreased genes

    python figures_and_tables/19_figure3_disease_de.py

Inputs   results/disease_de/   summary_counts.csv, core_three_controlled.json   (step 12)
Writes   figures/figure3_disease_de.{png,pdf,svg}
         tables/disease_de_counts.csv, tables/disease_core_signature.csv
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.gridspec import GridSpec

from plotting import (FIG_W, SURF, INK, GRID, CELL_TYPE_ORDER, F_TICK, F_AXLAB, F_ANNOT, F_SMALL,
                      style, panel_title, save, apply_style)

RES = "results/disease_de"
TOP_EACH = 15       # panels c, d: this many most increased and this many most decreased core genes (mean log2FC)
CORE3 = ["NICM", "ICM_noninfarcted", "ICM_infarcted"]      # the core signature is defined on these three
CONTROLLED = ["NICM", "ICM_noninfarcted", "ICM_infarcted"]   # columns estimated with study adjustment (set in load())
CONFOUNDED = ["HCM", "AS"]                                   # columns compared pooled, study-confounded (set in load())
LABEL = {"NICM": "NICM", "ICM_noninfarcted": "ICM\n(non-inf.)", "ICM_infarcted": "ICM\n(inf.)", "HCM": "HCM", "AS": "AS"}
UP, DOWN = "#c4352f", "#2a78d6"
BLUES = LinearSegmentedColormap.from_list("b", ["#eef4fc", "#86b6ef", "#2a78d6", "#0d366b"])
GREYS = LinearSegmentedColormap.from_list("g", ["#f2f2ef", "#c9ccc8", "#8d918c", "#4d504c"])
DIVERGE = LinearSegmentedColormap.from_list("d", [DOWN, "#f4f4f1", UP])


def load():
    global CONTROLLED, CONFOUNDED
    c = pd.read_csv(f"{RES}/summary_counts.csv")
    # every diagnosis the joint model estimates is a main column; those compared pooled are set apart
    CONTROLLED = [g for g in LABEL if (c.contrast.eq(g) & c.design.eq("joint")).any()]
    CONFOUNDED = [g for g in LABEL if g not in CONTROLLED and (c.contrast.eq(g) & c.design.eq("pooled")).any()]
    keep = (c.design.eq("joint") & c.contrast.isin(CONTROLLED)) | (c.design.eq("pooled") & c.contrast.isin(CONFOUNDED))
    core = json.load(open(f"{RES}/core_three_controlled.json"))
    return c[keep].copy(), core


def counts_heatmap(ax, c):
    cts = [ct for ct in CELL_TYPE_ORDER if ct in set(c.cell_type)]
    cols = CONTROLLED + CONFOUNDED
    for i, ct in enumerate(cts):
        for j, g in enumerate(cols):
            r = c[(c.cell_type == ct) & (c.contrast == g)]
            x = j + (0.35 if g in CONFOUNDED else 0)
            if r.empty:
                ax.add_patch(plt.Rectangle((x, i), 0.94, 0.9, facecolor=SURF, edgecolor=GRID, lw=0.8))
                ax.text(x + 0.47, i + 0.47, "–", ha="center", va="center", fontsize=F_ANNOT, color=INK)
                continue
            r = r.iloc[0]; n = int(r.n_sig)
            cmap = GREYS if g in CONFOUNDED else BLUES
            v = 0 if n == 0 else min(1.0, np.log10(n + 1) / np.log10(7000))
            col = cmap(v)
            ax.add_patch(plt.Rectangle((x, i), 0.94, 0.9, facecolor=col, edgecolor=SURF, lw=0.8))
            ax.text(x + 0.47, i + 0.47, f"{n:,}", ha="center", va="center", fontsize=F_ANNOT,
                    color="white" if v > 0.62 else INK)
    ax.set_xlim(-0.05, len(cols) + 0.35); ax.set_ylim(len(cts), -0.1)
    ax.set_yticks([i + 0.45 for i in range(len(cts))]); ax.set_yticklabels(cts, fontsize=F_TICK)
    ax.set_xticks([j + 0.47 + (0.35 if g in CONFOUNDED else 0) for j, g in enumerate(cols)])
    ax.set_xticklabels([LABEL[g] for g in cols], fontsize=F_TICK)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    panel_title(ax, "a", "Genes changed in disease")


def core_bars(ax, core):
    # only cell types with a core signature; those tested in all three diagnoses but sharing no gene are named in the text
    cts = [ct for ct in CELL_TYPE_ORDER if ct in core and len(core[ct]["up"]) + len(core[ct]["down"]) > 0]
    y = np.arange(len(cts))
    up = np.array([len(core[ct]["up"]) for ct in cts]); dn = np.array([len(core[ct]["down"]) for ct in cts])
    ax.barh(y, up, color=UP, height=0.62, label="up in disease")
    ax.barh(y, dn, left=up, color=DOWN, height=0.62, label="down in disease")
    for yi, u, d in zip(y, up, dn):
        ax.text(u + d + 0.8, yi, f"{u + d}", va="center", fontsize=F_ANNOT)
    ax.set_yticks(y); ax.set_yticklabels([ct.replace("Lymphatic Endothelial", "Lymphatic\nEndothelial") for ct in cts], fontsize=F_TICK); ax.invert_yaxis()
    ax.set_xlabel("Core genes", fontsize=F_AXLAB); ax.set_xlim(0, max(up + dn) * 1.18)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.legend(loc="lower right")
    panel_title(ax, "b", "Core signature size")


def core_heat(ax, core, ct, letter):
    d = pd.DataFrame(core[ct]["lfc"], index=CORE3).T
    if TOP_EACH:
        m = d.mean(axis=1).sort_values(ascending=False)
        d = d.loc[list(m[m > 0].index[:TOP_EACH]) + list(m[m < 0].index[-TOP_EACH:])]
    d = d.loc[d.mean(axis=1).sort_values(ascending=False).index]
    m = np.abs(d.values).max()
    ax.imshow(d.T.values, cmap=DIVERGE, norm=TwoSlopeNorm(0, -m, m), aspect="auto")
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.index, rotation=90, fontsize=F_SMALL, style="italic")
    ax.set_yticks(range(3)); ax.set_yticklabels([LABEL[g].replace("\n", " ") for g in CORE3], fontsize=F_TICK)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    sm = plt.cm.ScalarMappable(cmap=DIVERGE, norm=TwoSlopeNorm(0, -m, m))
    cb = plt.colorbar(sm, ax=ax, fraction=0.025, pad=0.01); cb.ax.tick_params(labelsize=F_SMALL)
    cb.set_label("log$_2$FC", fontsize=F_ANNOT); cb.outline.set_visible(False)
    up, dn = len(core[ct]["up"]), len(core[ct]["down"])
    ax.set_ylabel(f"{ct}s", fontsize=F_AXLAB)
    panel_title(ax, letter, f"{ct} core signature ({up} up, {dn} down)")


def figure(c, core):
    fig = plt.figure(figsize=(FIG_W, 10.4), facecolor="white")
    gs = GridSpec(3, 2, figure=fig, left=0.19, right=0.97, top=0.975, bottom=0.08, hspace=0.55, wspace=0.55,
                  height_ratios=[1.45, 0.7, 0.7], width_ratios=[1.35, 1])
    axa = fig.add_subplot(gs[0, 0]); axb = fig.add_subplot(gs[0, 1])
    axc = fig.add_subplot(gs[1, :]); axd = fig.add_subplot(gs[2, :])
    for ax in (axb,): style(ax)
    counts_heatmap(axa, c); core_bars(axb, core)
    core_heat(axc, core, "Cardiomyocyte", "c"); core_heat(axd, core, "Fibroblast", "d")
    save(fig, "figures/figure3_disease_de"); plt.close(fig)


def tables(c, core):
    os.makedirs("tables", exist_ok=True)
    c[["cell_type", "contrast", "design", "studies", "n_disease", "n_healthy", "genes_tested", "n_sig", "n_up", "n_down"]] \
        .to_csv("tables/disease_de_counts.csv", index=False)
    rows = []
    for ct, v in core.items():
        for g, l in v["lfc"].items():
            rows.append(dict(cell_type=ct, gene=g, direction="up" if l[0] > 0 else "down",
                             **{f"log2fc_{k}": x for k, x in zip(CORE3, l)}))
    pd.DataFrame(rows).to_csv("tables/disease_core_signature.csv", index=False)


def main():
    global RES, TOP_EACH
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=RES, help="output folder of step 12")
    ap.add_argument("--top-each", type=int, default=TOP_EACH,
                    help="panels c, d: show this many most increased and this many most decreased core genes (0 = all)")
    args = ap.parse_args(); RES, TOP_EACH = args.res, args.top_each
    apply_style()
    c, core = load()
    figure(c, core); tables(c, core)
    print("wrote figures/figure3_disease_de, tables/disease_de_counts.csv, tables/disease_core_signature.csv")


if __name__ == "__main__":
    main()
