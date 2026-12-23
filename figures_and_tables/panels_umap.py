"""
panels_umap.py — UMAP panels of the integrated scANVI latent space (Figure 2g, h).

Points are drawn in random order so that no category is systematically painted over another. Only the cells and
nuclei whose consensus label was assigned by scANVI are shown; those labelled by CellTypist are left out.

Input    data/adata_obs_ensemble.parquet (umap_0, umap_1: UMAP of the scANVI latent space of the selected model)
"""

import pandas as pd
from matplotlib.lines import Line2D

from plotting import SHORT, PARQUET, F_SMALL, panel_title


def load():
    d = pd.read_parquet(PARQUET, columns=["umap_0", "umap_1", "cell_type_pred_ensemble", "study", "cell_type_pred_source"])
    d = d[d.cell_type_pred_source.astype(str) == "scANVI"]     # only cells whose label was assigned by scANVI
    d = d.sample(frac=1, random_state=0)                      # random draw order
    lab = pd.DataFrame(index=d.index)
    lab["cell type"] = d.cell_type_pred_ensemble.astype(str)
    lab["study"] = d.study.astype(str).map(SHORT).fillna("Other")
    assert lab.notna().all().all()
    return d.umap_0.values, d.umap_1.values, lab


def panel(ax, x, y, cat, colors, letter, title, ncol, legend=True):
    order = [k for k in colors if k in set(cat)]
    c = cat.map(colors).values
    ax.scatter(x, y, c=c, s=0.25, alpha=0.6, linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal", adjustable="datalim")
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("UMAP 1", fontsize=F_SMALL, labelpad=2, loc="left")
    ax.set_ylabel("UMAP 2", fontsize=F_SMALL, labelpad=2, loc="bottom")
    h = [Line2D([], [], marker="o", ls="", ms=7, mfc=colors[k], mec="white", label=k) for k in order]
    if legend:
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=ncol)
    panel_title(ax, letter, title)
    return h
