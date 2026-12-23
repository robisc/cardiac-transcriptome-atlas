#!/usr/bin/env python
"""
22_supp_figure2_cm_programmes.py — Supplementary Figure 2: cardiomyocyte gene programmes in disease.

Cardiomyocytes are described by gene programmes that were fixed from publications before scoring (step 13), scored per
nucleus (step 14) and tested per donor against healthy donors (step 16).

a, b  UMAP of the ventricular cardiomyocyte nuclei, coloured by the per-nucleus score of the cardiomyocyte stress
      programme and of the adult contractile and calcium-handling programme
c     donor-level effect of each diagnosis on each of the twelve programmes, in healthy SD, at equal age and study
d     share of stress-high nuclei per donor
e     donor score of the contractile and calcium-handling programme

    python figures_and_tables/22_supp_figure2_cm_programmes.py

Inputs   results/cm_programme_analysis/ (step 16), results/cm_programmes/ (steps 13, 14), results/cm_nuclei/ (step 15)
Writes   figures/supp_figure2_cm_programmes.{png,pdf,svg}, tables/cm_programme_effects.csv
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

from plotting import (FIG_W, SURF, INK, GRID, F_TICK, F_AXLAB, F_ANNOT, F_SMALL, style, panel_title, save,
                      apply_style, study_handles, STUDY_SHORT, GLABEL, fmt_p)
from plotting import DONOR_STUDY_COLORS as STUDY_COLORS

RES = "results/cm_programme_analysis"
SCORES = "results/cm_programmes/cm_programme_scores.csv.gz"
CELLS = "results/cm_nuclei/cm_nuclei.csv.gz"
PROGS = "results/cm_programmes/cm_programmes.json"
OUT = "figures/supp_figure2_cm_programmes"
CONTRASTS = ["NICM", "ICM_noninfarcted", "ICM_infarcted"]
CLABEL = ["NICM", "ICM\n(non-inf.)", "ICM\n(inf.)"]
UP, DOWN = "#c4352f", "#2a78d6"
DIVERGE = LinearSegmentedColormap.from_list("d", [DOWN, "#f4f4f1", UP])
SEQ = LinearSegmentedColormap.from_list("s", ["#e9ebe7", "#f1c9a0", "#e08a4f", "#b8402a", "#6f1414"])
SEQ_B = LinearSegmentedColormap.from_list("b", ["#e9ebe7", "#b9d3f3", "#6da7ec", "#2a78d6", "#0d366b"])
short = lambda s: STUDY_SHORT.get(s, "Other")


def load():
    progs = json.load(open(PROGS))["programmes"]
    eff = pd.read_csv(f"{RES}/disease_effects.csv"); eff = eff[eff.model.eq("age + study")]
    E = eff.reset_index(drop=True)                      # each diagnosis against healthy donors
    don = pd.read_csv(f"{RES}/donor_scores.csv", index_col=0)
    share = pd.read_csv(f"{RES}/nucleus_share_by_donor.csv", index_col=0)
    se = pd.read_csv(f"{RES}/share_effects.csv")
    summ = json.load(open(f"{RES}/summary.json"))
    return progs, E, don, share, se, summ


def umap(ax, x, y, v, cmap, letter, title, cbar_label):
    lo, hi = np.percentile(v, [2, 98])
    o = np.random.default_rng(0).permutation(len(v))
    sc = ax.scatter(x[o], y[o], c=v[o], s=0.35, cmap=cmap, vmin=lo, vmax=hi, linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="datalim")
    for s in ax.spines.values(): s.set_visible(False)
    cb = plt.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.045, pad=0.02, aspect=28)
    cb.ax.tick_params(labelsize=F_SMALL, length=2); cb.outline.set_visible(False)
    cb.set_label(cbar_label, fontsize=F_SMALL)
    panel_title(ax, letter, title)


def effects(ax, progs, E):
    order = list(progs)
    lab = {k: progs[k]["label"] for k in order}
    lab["cm_stress"] = "Cardiomyocyte stress"; lab["calcium_contractile"] = "Contractile and calcium handling"
    for i, k in enumerate(order):
        for j, c in enumerate(CONTRASTS):
            r = E[(E.programme == k) & (E.contrast == c)].iloc[0]
            sig = bool(r.fdr < 0.05)                                   # bold frame: q < 0.05 (Benjamini-Hochberg)
            col = DIVERGE(TwoSlopeNorm(0, -3, 3)(np.clip(r.delta, -3, 3)))
            ax.add_patch(plt.Rectangle((j, i), 0.94, 0.9, facecolor=col, edgecolor=INK if sig else SURF, lw=1.6 if sig else 0.8, zorder=3 if sig else 2))
            ax.text(j + 0.47, i + 0.47, f"{r.delta:+.1f}", ha="center", va="center", fontsize=F_ANNOT,
                    fontweight="700" if sig else "normal", color="white" if abs(r.delta) > 2.1 else INK, zorder=4)
    ax.set_xlim(-0.05, len(CONTRASTS)); ax.set_ylim(len(order), -0.1)
    ax.set_yticks([i + 0.45 for i in range(len(order))]); ax.set_yticklabels([lab[k] for k in order], fontsize=F_TICK)
    ax.set_xticks([j + 0.47 for j in range(len(CONTRASTS))]); ax.set_xticklabels(CLABEL, fontsize=F_SMALL)
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)


def strip(ax, D, y, letter, title, ylabel, ann, zero=True, fmt="{:+.2f}", pct=False):
    cats = ["healthy", "NICM", "ICM_noninfarcted", "ICM_infarcted"]
    rng = np.random.default_rng(1)
    for i, c in enumerate(cats):
        g = D[D.group.eq(c)]
        ax.scatter(i + rng.uniform(-0.26, 0.26, len(g)), g[y], s=20, c=g.study.map(short).map(STUDY_COLORS), edgecolor=SURF, lw=0.5, zorder=3)
        ax.plot([i - 0.33, i + 0.33], [g[y].mean()] * 2, color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
    lo, hi = (0.0, 100.0) if pct else ax.get_ylim(); span = hi - lo      # a percentage axis runs from 0 to 100; the room above it holds the annotations
    ax.set_ylim(lo - 0.10 * span, hi + 0.22 * span)
    for i, c in enumerate(cats):
        ax.text(i, lo - 0.085 * span, f"n = {int(D.group.eq(c).sum())}", ha="center", va="bottom", fontsize=F_SMALL)
        if c in ann:
            d, p = ann[c]
            ax.text(i, hi + 0.04 * span, f"{fmt.format(d)}\n{fmt_p(p)}", ha="center", va="bottom", fontsize=F_SMALL,
                    fontweight="600" if p < 0.05 else "normal")
    if zero: ax.axhline(0, color=INK, lw=0.7, ls=(0, (3, 3)))
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([GLABEL[c].replace(" (", "\n(") for c in cats], fontsize=F_TICK)
    ax.set_ylabel(ylabel, fontsize=F_AXLAB); ax.yaxis.grid(True, color=GRID, lw=0.6)
    if pct:
        ax.set_yticks(range(0, 101, 20)); ax.spines["left"].set_bounds(0, 100)
    panel_title(ax, letter, title)


def main():
    global RES
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=RES, help="output folder of step 16")
    RES = ap.parse_args().res
    apply_style()
    progs, E, don, share, se, summ = load()
    s = pd.read_csv(SCORES, index_col=0, usecols=["new_index", "score_cm_stress", "score_calcium_contractile"])
    c = pd.read_csv(CELLS, index_col=0, usecols=["new_index", "umap_1", "umap_2"]).loc[s.index]
    print(f"UMAP panels: {len(s):,} nuclei")

    fig = plt.figure(figsize=(FIG_W, 10.2), facecolor="white")
    gs = GridSpec(2, 1, figure=fig, left=0.03, right=0.985, top=0.975, bottom=0.085, hspace=0.24, height_ratios=[1, 0.9])
    top = gs[0].subgridspec(1, 3, wspace=0.04, width_ratios=[1, 1, 1.25])
    x, y = c.umap_1.to_numpy(), c.umap_2.to_numpy()
    umap(fig.add_subplot(top[0]), x, y, s.score_cm_stress.to_numpy(), SEQ, "a", "Cardiomyocyte stress", "Cardiomyocyte-stress score per nucleus")
    umap(fig.add_subplot(top[1]), x, y, s.score_calcium_contractile.to_numpy(), SEQ_B, "b", "Contractile and calcium handling", "Contractile and calcium-handling score per nucleus")
    inner = top[2].subgridspec(1, 2, width_ratios=[1.0, 1], wspace=0)
    effects(fig.add_subplot(inner[1]), progs, E)
    axt = fig.add_subplot(inner[0]); axt.axis("off"); panel_title(axt, "c", "Programmes in disease")

    bot = gs[1].subgridspec(1, 3, wspace=0.36, width_ratios=[0.05, 1, 1])
    ref = set(summ["share_ref_studies"])
    S = share[share.study.isin(ref)]
    a_share = {r.contrast: (r.delta, r.p) for r in se[se.programme.eq("cm_stress")].itertuples() if r.contrast in CONTRASTS[:3]}
    ax = fig.add_subplot(bot[1]); style(ax)
    strip(ax, S, "cm_stress", "d", "Stress-high nuclei", "Stress-high nuclei\n(% of the donor's nuclei)", a_share, zero=False, fmt="{:+.0f} pp", pct=True)
    D = don[don.z_reference.eq("own-study healthy")]
    a_cal = {r.contrast: (r.delta, r.p) for r in E[E.programme.eq("calcium_contractile")].itertuples() if r.contrast in CONTRASTS[:3]}
    ax = fig.add_subplot(bot[2]); style(ax)
    strip(ax, D, "calcium_contractile", "e", "Contractile and calcium handling", "Contractile and calcium handling\ndonor score (healthy SD)", a_cal)
    studies = [k for k in STUDY_COLORS if k in set(S.study.map(short)) | set(D.study.map(short))]
    h = study_handles(studies)
    fig.legend(handles=h, loc="lower center", ncol=len(h), bbox_to_anchor=(0.52, 0.005))
    save(fig, OUT); plt.close(fig)

    lab = {k: v["label"] for k, v in progs.items()}
    t = E.assign(programme_label=E.programme.map(lab))[["programme_label", "kind", "contrast", "delta", "ci_lo", "ci_hi", "p", "fdr",
                                                           "n_disease", "n_healthy", "studies"]]
    os.makedirs("tables", exist_ok=True)
    t.to_csv("tables/cm_programme_effects.csv", index=False)
    print("wrote", OUT, "and tables/cm_programme_effects.csv")


if __name__ == "__main__":
    main()
