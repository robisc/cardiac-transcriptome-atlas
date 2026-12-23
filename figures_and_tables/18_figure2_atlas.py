#!/usr/bin/env python
"""
18_figure2_atlas.py — Figure 2: the integrated atlas.

a-f   atlas overview: donors, samples, cells and nuclei per study, age, sex, diagnoses, cell types, depth
g, h  UMAP of the scANVI latent space, coloured by consensus cell type and by study
i, j  integration benchmarking across the hyperparameter grid

    python figures_and_tables/18_figure2_atlas.py

Inputs   data/adata_obs_ensemble.parquet, results/integration_benchmark/summary_all_runs.csv
Writes   figures/figure2_atlas.{png,pdf,svg}
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

import plotting as ov
import panels_benchmark as hp
import panels_umap as um
from plotting import FIG_W, CT_COLORS, CELL_TYPE_ORDER, STUDY_COLORS, apply_style, save, study_handles

OUT = "figures/figure2_atlas"
# vertical layout in inches, from the bottom: benchmarking row, UMAP row, legend band, overview block
HP_H = 3.95                  # benchmarking row (axes 3.05 high, 0.65 below for the x axis)
UMAP_H, UMAP_PAD = 4.55, 0.3   # UMAP axes and the room below them for the "UMAP 1" label
BAND = 0.95                  # legends between the overview block and the UMAPs
OV_H, OV_CUT = 6.3, 0.3      # overview block; its lowest 0.3 in is used by the legend band


def main():
    apply_style()
    umap_y = HP_H + UMAP_PAD
    band_y = umap_y + UMAP_H + 0.3                    # 0.3 in for the panel letters of the UMAPs
    ov_base = band_y + BAND - OV_CUT
    H = ov_base + OV_H
    fig = plt.figure(figsize=(FIG_W, H), facecolor="white")

    # ── a-f  atlas overview ───────────────────────────────────────────────────────────────
    d, order = ov.load()
    ov.draw_panels(fig, d, order, H, base=ov_base, legend=False)

    # ── g, h  UMAP of the scANVI latent space, by cell type and by study ──────────────────
    x, y, lab = um.load()
    w = 0.455
    axg = fig.add_axes([0.035, umap_y / H, w, UMAP_H / H])
    axh = fig.add_axes([0.99 - w, umap_y / H, w, UMAP_H / H])
    ct = {k: CT_COLORS[k] for k in CELL_TYPE_ORDER}
    um.panel(axg, x, y, lab["cell type"], ct, "g", "Cell type", 3, legend=False)
    um.panel(axh, x, y, lab["study"], dict(STUDY_COLORS), "h", "Study", 3, legend=False)

    # one legend band between the two blocks: cell types (panels e and g) on the left, studies (a-c, f and h) on the right
    yb = (band_y + BAND - 0.05) / H
    fig.legend(handles=[Patch(facecolor=CT_COLORS[k], edgecolor="none", label=k) for k in CELL_TYPE_ORDER],
               loc="upper center", bbox_to_anchor=(0.035 + w / 2 + 0.03, yb), ncol=3, handlelength=0.9, handleheight=0.9,
               title="Cell type (e, g)", alignment="left")
    fig.legend(handles=study_handles(set(lab["study"])), loc="upper center", bbox_to_anchor=(0.99 - w / 2 + 0.03, yb), ncol=3,
               title="Study (a–c, f, h)", alignment="left")

    # ── i, j  integration benchmarking ────────────────────────────────────────────────────
    s, sel = hp.load()
    hp.draw_panels(*hp.add_axes(fig, H), s, sel, letters=("i", "j"))

    save(fig, OUT); plt.close(fig)
    print(f"wrote {OUT}.{{png,pdf,svg}}  ({d.donor.nunique()} donors, {len(d):,} cells and nuclei; {len(x):,} in the UMAPs; {len(s)} configurations)")


if __name__ == "__main__":
    main()
