"""
plotting.py — the look shared by all figures, and the atlas overview panels (Figure 2a-f).

Colour policy: study panels are coloured by study (STUDY_COLORS, Dark2 hues so they stay distinct from the Tableau
cell-type palette; studies a panel does not name are grey). Cell types use one palette in every figure (CT_COLORS).
All text is black and the background is white.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

PARQUET = "data/adata_obs_ensemble.parquet"      # cell-level metadata of the atlas, one row per cell or nucleus

# ── visual language ──────────────────────────────────────────────────────────────────────
DIM, SURF = "#9aa5b1", "#fcfcfb"
INK = SEC = MUT = "black"                  # all text black
GRID = "#e6e6e2"
F_ACC, M_ACC = "#eb6834", "#2a78d6"          # female / male, reference palette slots 2 and 1
# Figures are drawn FIG_W inches wide and placed at text width (16.2 cm, A4 with 2.4 cm margins),
# a 0.55x reduction, so these sizes print at roughly 6.4 / 6.9 / 7.8 / 8.3 / 6.1 pt.
FIG_W = 11.5
F_TICK, F_AXLAB, F_PANEL, F_SUP, F_ANNOT = 11.5, 12.5, 14, 15, 11
# one type scale for every figure: panel title, axis label, tick label, in-plot annotation, legend, dense labels
F_LEG, F_SMALL = 10.5, 9.5
# shared column grid (figure fractions): left margin for the study names, right edge, gap, width of
# columns 1-2, width of column 3, and the inset a column-3 panel with its own y axis needs
COL_L, COL_R, COL_G, COL_W = 0.165, 0.985, 0.035, 0.232
COL_W3 = COL_R - COL_L - 2 * COL_G - 2 * COL_W
COL_X = [COL_L, COL_L + COL_W + COL_G, COL_L + 2 * (COL_W + COL_G)]
COL_INSET = 0.065

CELL_TYPE_ORDER = [
    "Cardiomyocyte", "Fibroblast", "Endothelial cell", "Mural cell",
    "Myeloid", "Lymphoid", "Neural cell", "Adipocyte",
    "Lymphatic Endothelial cell", "Mast cell", "Mesothelial cell",
]
CT_COLORS = dict(zip(CELL_TYPE_ORDER, [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2",
    "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7",
    "#9C755F", "#BAB0AC", "#499894",
]))

SHORT = {"KoeningNatCVR2022": "Koenig 2022", "ChaffinNature2022": "Chaffin 2022",
         "KuppeNature2022": "Kuppe 2022", "HeartCellAtlasNature2023": "Kanemaru 2023",
         "SimonsonCellRep2023": "Simonson 2023"}
# one colour per named study in every figure, in this order; studies a figure does not name are "Other"
STUDY_COLORS = {"Koenig 2022": "#1b9e77", "Chaffin 2022": "#d95f02", "Kuppe 2022": "#7570b3",
                "Kanemaru 2023": "#e7298a", "Simonson 2023": "#66a61e", "Tucker 2020": "#e6ab02", "Other": DIM}
GROUPS = ["Healthy", "NICM", "ICM (inf.)", "ICM (non-inf.)", "HCM", "AS"]
GMAP = {"healthy": "Healthy", "NICM": "NICM", "ICM_infarcted": "ICM (inf.)",
        "ICM_noninfarcted": "ICM (non-inf.)", "HCM": "HCM", "AS": "AS"}


# ── labels shared by the donor-level figures (Figure 4, Supplementary Figure 2) ───────────
STUDY_SHORT = {"KoeningNatCVR2022": "Koenig 2022", "HeartCellAtlasNature2023": "Kanemaru 2023",
               "SimonsonCellRep2023": "Simonson 2023", "TuckerCirculation2020": "Tucker 2020",
               "KuppeNature2022": "Kuppe 2022"}
DONOR_STUDY_COLORS = {k: v for k, v in STUDY_COLORS.items() if k in set(STUDY_SHORT.values()) | {"Other"}}   # shared colours and order
GLABEL = GMAP


def fmt_num(p):
    """p as in the manuscript text: three decimals below 0.1 (0.016, 0.057), two from 0.1 (0.52)."""
    return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"


def fmt_p(p):
    return "p < 0.001" if p < 0.001 else f"p = {fmt_num(p)}"


def register_italic_face():
    """Give matplotlib an italic face of the figure font, so that gene symbols (style="italic") are drawn in italics.

    matplotlib (3.10) reads only the first face of a font collection (.ttc). It therefore knows Helvetica Neue in upright
    only and draws style="italic" text upright, without a warning. Where the system has the collection (macOS), its italic
    face is saved once as a file of its own in matplotlib's cache directory and registered from there. On other systems the
    figures use the next font of the style (Arial, DejaVu Sans), which bring their own italic face.
    """
    import warnings
    from matplotlib import font_manager
    if any(f.name == "Helvetica Neue" and f.style == "italic" for f in font_manager.fontManager.ttflist):
        return
    collection = "/System/Library/Fonts/HelveticaNeue.ttc"
    ttf = os.path.join(matplotlib.get_cachedir(), "HelveticaNeue-Italic.ttf")
    if not os.path.exists(ttf) and not os.path.exists(collection):
        return
    try:
        if not os.path.exists(ttf):
            from fontTools.ttLib import TTCollection
            faces = TTCollection(collection).fonts
            next(f for f in faces if f["name"].getDebugName(4) == "Helvetica Neue Italic").save(ttf)
        font_manager.fontManager.addfont(ttf)
    except Exception as err:                 # other system or font: say so instead of drawing upright silently
        warnings.warn(f"no italic face for Helvetica Neue ({err!r}): gene symbols will be drawn upright")


def apply_style():
    """The look shared by all figures: font, black text, frameless legends at one size, white background."""
    register_italic_face()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
        "legend.frameon": False, "legend.fontsize": F_LEG, "legend.title_fontsize": F_LEG, "legend.handletextpad": 0.3,
        "legend.columnspacing": 1.0, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.2,
        "figure.facecolor": "white", "savefig.facecolor": "white"})


def study_handles(names, ms=7):
    """Legend handles for the named studies, in the shared order and colours."""
    return [Line2D([], [], marker="o", ls="", ms=ms, mfc=STUDY_COLORS[k], mec=SURF, label=k) for k in STUDY_COLORS if k in set(names)]


def style(ax):
    ax.set_facecolor("none")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID); ax.spines[s].set_linewidth(0.9)
    ax.tick_params(colors="#52514e", labelcolor=INK, labelsize=F_TICK, length=3.5, width=0.9)
    ax.set_axisbelow(True)


def hide_row_labels(ax):
    """Panels to the right of a labelled panel share its rows, so drop the repeated study names."""
    ax.tick_params(axis="y", labelleft=False, length=0)


def save(fig, out):
    """Save at exactly FIG_W wide (only the height is cropped to content), so every figure placed at
    \\textwidth is scaled by the same factor and prints with the same font sizes."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    bbox = matplotlib.transforms.Bbox([[0, tight.y0 - 0.05], [FIG_W, tight.y1 + 0.05]])
    for ext, dpi in [("png", 300), ("pdf", None), ("svg", None)]:
        fig.savefig(f"{out}.{ext}", dpi=dpi, bbox_inches=bbox, transparent=False, facecolor="white")


def panel_title(ax, letter, text=None, pad=5):
    """Panel letter only; `text` describes the panel in the calling code and is not drawn."""
    ax.set_title(letter, loc="left", fontsize=F_PANEL, color=INK, fontweight="600", pad=pad)


def load():
    cols = ["study", "donor", "sample", "age", "sex",
            "disease_state_cons_lvl1", "cell_type_pred_ensemble"]
    d = pq.read_table(PARQUET, columns=cols).to_pandas()
    for c in cols:
        d[c] = d[c].astype(str)
    d["age"] = pd.to_numeric(d["age"], errors="coerce")
    top = d.groupby("study").donor.nunique().sort_values(ascending=False).head(5).index
    d["grp"] = np.where(d.study.isin(top), d.study.map(SHORT).fillna(d.study), "Other")
    return d, [SHORT[s] for s in top] + ["Other"]


def draw_panels(fig, d, order, H, base=0.0, legend=True):
    """Panels a-f on `fig` (height H inches). `base` lifts the block by that many inches, so a taller figure
    can place further panels below it; `legend=False` leaves the cell-type legend to the caller."""
    don = d.drop_duplicates("donor").set_index("donor")
    rows = order[::-1]                                   # bottom-to-top for the horizontal panels
    # explicit axes positions: only the leftmost panel of each row carries the study names, so the
    # gaps between a|b|c and d|e are narrow, while f (own y axis) is inset to leave room for its labels
    W, W3, xs_col = COL_W, COL_W3, COL_X
    # vertical layout in inches (text sizes are absolute, so gaps are too), converted to fractions
    top_y, top_h, bot_y, bot_h = (base + 3.9) / H, 2.15 / H, (base + 0.85) / H, 2.05 / H
    f_inset = COL_INSET
    axa, axb = (fig.add_axes([x, top_y, W, top_h]) for x in xs_col[:2])
    axc = fig.add_axes([xs_col[2], top_y, W3, top_h])
    axd, axe = (fig.add_axes([x, bot_y, W, bot_h]) for x in xs_col[:2])
    axf = fig.add_axes([xs_col[2] + f_inset, bot_y, W3 - f_inset, bot_h])
    for ax in (axa, axb, axc, axd, axe, axf):
        style(ax)
    ylim_top = (-0.6, len(rows) + 0.05)                  # shared by a-c so their rows line up

    # ── a  age distribution ───────────────────────────────────────────────────────────────
    xs = np.linspace(0, 90, 300)
    for i, g in enumerate(rows):
        col = STUDY_COLORS[g]
        a = don.loc[don.grp.eq(g), "age"].dropna().values
        if len(a) > 2:
            k = gaussian_kde(a)(xs)
            k = k / k.max() * 0.82
            axa.fill_between(xs, i, i + k, color=col, alpha=0.28, lw=0, zorder=2)
            axa.plot(xs, i + k, color=col, lw=1.4, zorder=3)
        axa.plot(a, np.full(len(a), i - 0.055), "|", color=col, ms=4.5, mew=0.9, alpha=0.8, zorder=4)
    axa.set_yticks(np.arange(len(rows))); axa.set_yticklabels(rows, fontsize=F_TICK)
    axa.set_ylim(*ylim_top); axa.set_xlim(0, 90)
    axa.set_xlabel("Donor age (years)", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axa.xaxis.grid(True, color=GRID, lw=0.8)
    panel_title(axa, "a", "Age distribution")

    # ── b  donors by diagnosis ────────────────────────────────────────────────────────────
    # one entry per donor and diagnosis, so donors with both an infarcted and a remote zone
    # (three Kuppe, three Rao) count in both ICM columns, matching the totals quoted in the text
    dd = d.drop_duplicates(["donor", "disease_state_cons_lvl1"])
    n = dd.groupby(["grp", dd.disease_state_cons_lvl1.map(GMAP)]).size().unstack(fill_value=0)
    n = n.reindex(index=rows, columns=GROUPS, fill_value=0)
    for i, g in enumerate(rows):
        for j, c in enumerate(GROUPS):
            v = int(n.loc[g, c])
            if v:
                axb.scatter(j, i, s=30 + v * 17, c=STUDY_COLORS[g], alpha=0.6, edgecolor=SURF, lw=1.2, zorder=3)
                axb.annotate(str(v), (j, i), ha="center", va="center", fontsize=F_ANNOT - 1.5,
                             color=INK, fontweight="600", zorder=4)
    axb.set_xticks(range(len(GROUPS)))
    axb.set_xticklabels(GROUPS, rotation=32, ha="right", fontsize=F_TICK)
    axb.set_yticks(range(len(rows))); hide_row_labels(axb)
    axb.set_xlim(-0.6, len(GROUPS) - 0.4); axb.set_ylim(*ylim_top)
    axb.grid(True, color=GRID, lw=0.8)
    panel_title(axb, "b", "Donors by diagnosis")

    # ── c  nuclei per sample ──────────────────────────────────────────────────────────────
    per = d.groupby(["grp", "sample"]).size().rename("n").reset_index()
    rng = np.random.default_rng(42)
    for i, g in enumerate(rows):
        v = per.loc[per.grp.eq(g), "n"].values
        axc.scatter(v, i + rng.uniform(-0.22, 0.22, len(v)), s=11, c=STUDY_COLORS[g],
                    alpha=0.5, edgecolor="none", zorder=3)
        axc.plot([np.median(v)] * 2, [i - 0.33, i + 0.33], color=INK, lw=2.0, zorder=4)
    axc.set_xscale("log")
    axc.set_yticks(range(len(rows))); hide_row_labels(axc)
    axc.set_ylim(*ylim_top)
    axc.set_xlabel("Cells and nuclei per sample", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axc.xaxis.grid(True, color=GRID, lw=0.8)
    panel_title(axc, "c", "Sample depth")

    # ── d  sex balance ────────────────────────────────────────────────────────────────────
    for i, g in enumerate(rows):
        s = don.loc[don.grp.eq(g), "sex"].str.upper().str[0]
        tot = int(s.isin(["F", "M"]).sum())
        if not tot:
            continue
        f, m = 100 * (s == "F").sum() / tot, 100 * (s == "M").sum() / tot
        axd.plot([f, m], [i, i], color=DIM, lw=2.0, zorder=2, solid_capstyle="round")
        axd.scatter([f], [i], s=52, c=F_ACC, edgecolor=SURF, lw=1.2, zorder=3)
        axd.scatter([m], [i], s=52, c=M_ACC, edgecolor=SURF, lw=1.2, zorder=3)
    axd.axvline(50, color=MUT, lw=1.0, ls=(0, (4, 3)), zorder=1)
    axd.set_yticks(range(len(rows))); axd.set_yticklabels(rows, fontsize=F_TICK)
    axd.set_xlim(0, 100); axd.set_ylim(-0.7, len(rows) - 0.3)
    axd.set_xlabel("% of donors", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axd.xaxis.grid(True, color=GRID, lw=0.8)
    axd.legend(handles=[Line2D([], [], marker="o", ls="", ms=7, mfc=F_ACC, mec=SURF, label="Female"),
                        Line2D([], [], marker="o", ls="", ms=7, mfc=M_ACC, mec=SURF, label="Male")],
               loc="upper right", bbox_to_anchor=(1.0, 1.04), borderpad=0.2)
    panel_title(axd, "d", "Sex balance")

    # ── e  cell-type composition ──────────────────────────────────────────────────────────
    comp = d.groupby(["grp", "cell_type_pred_ensemble"]).size().unstack(fill_value=0)
    comp = comp.reindex(index=rows, columns=CELL_TYPE_ORDER, fill_value=0)
    pct = 100 * comp.div(comp.sum(axis=1), axis=0)
    left = np.zeros(len(rows))
    for ct in CELL_TYPE_ORDER:
        w = pct[ct].values
        axe.barh(range(len(rows)), w, left=left, height=0.68, color=CT_COLORS[ct],
                 edgecolor=SURF, linewidth=0.9, zorder=3, label=ct)   # surface gap between fills
        left += w
    axe.set_yticks(range(len(rows))); hide_row_labels(axe)
    axe.set_xlim(0, 100); axe.set_ylim(-0.7, len(rows) - 0.3)
    axe.set_xlabel("% of cells and nuclei", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axe.xaxis.grid(True, color=GRID, lw=0.8)
    panel_title(axe, "e", "Cell-type composition")
    if legend:
        axe.legend(loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=4, handlelength=0.9, handleheight=0.9)

    # ── f  scale and depth per study ──────────────────────────────────────────────────────
    st = d.groupby("study").agg(donors=("donor", "nunique"),
                                samples=("sample", "nunique"), cells=("study", "size"))
    st["mean_cells"] = st.cells / st.samples
    big = st.index.isin(SHORT)
    axf.scatter(st.donors[~big], st.mean_cells[~big], s=np.sqrt(st.cells[~big]) / 3.6,
                c=DIM, alpha=0.55, edgecolor=SURF, lw=1.0, zorder=2)
    axf.scatter(st.donors[big], st.mean_cells[big], s=np.sqrt(st.cells[big]) / 3.6,
                c=[STUDY_COLORS[SHORT[s]] for s in st.index[big]], alpha=0.85, edgecolor=SURF, lw=1.3, zorder=3)
    # short names in small type: full names do not fit, and colours already match the rows of a-c
    tag = {"KoeningNatCVR2022": ("Koenig", (0, -9, "center", "top")),
           "ChaffinNature2022": ("Chaffin", (8, 0, "left", "center")),
           "KuppeNature2022": ("Kuppe", (0, 8, "center", "bottom")),
           "HeartCellAtlasNature2023": ("Kanemaru", (0, -10, "center", "top")),
           "SimonsonCellRep2023": ("Simonson", (-5, 7, "center", "bottom"))}
    for s in st.index[big]:
        name, (dx, dy, ha, va) = tag[s]
        axf.annotate(name, (st.donors[s], st.mean_cells[s]), xytext=(dx, dy),
                     textcoords="offset points", ha=ha, va=va,
                     fontsize=F_ANNOT - 2, color=INK, zorder=5)
    axf.set_yscale("log"); axf.set_ylim(1.5e2, 3e4)
    axf.set_xlabel("Donors per study", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axf.set_ylabel("Mean sample depth", fontsize=F_AXLAB, color=SEC, labelpad=6)
    axf.set_xlim(-4, 56)
    axf.grid(True, color=GRID, lw=0.8)
    panel_title(axf, "f", "Scale and depth")
    return axe
