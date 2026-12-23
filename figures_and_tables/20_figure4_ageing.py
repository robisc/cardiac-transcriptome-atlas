#!/usr/bin/env python
"""
20_figure4_ageing.py — Figure 4: the ageing signature in cardiomyocytes and fibroblasts, and the ageing score in disease.

Scoring (step 17): z against each study's healthy donors, every donor of a discovery study scored out-of-fold by the
leave-one-study-out signature that never saw that study, scores in healthy-SD units, chronological age in every
disease model.

a, b  genes associated with age in healthy donors         c     score against age, in-sample and out-of-fold
d, e  out-of-fold score against age in healthy donors     f     transfer to each held-out study
g, h  age-adjusted score per donor by diagnosis, with the contrast of ICM (infarcted regions) against healthy donors

    python figures_and_tables/20_figure4_ageing.py

Inputs   results/ageing_signature/{Cardiomyocyte,Fibroblast}/   (step 17)
Writes   figures/figure4_ageing.{png,pdf,svg}
         tables/age_signature_genes.csv, tables/age_score_disease_models.csv, tables/age_score_infarct_vs_remote.csv
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.gridspec import GridSpec
from scipy.stats import spearmanr

from plotting import (FIG_W, DIM, SURF, INK, GRID, CT_COLORS, F_TICK, F_AXLAB, F_ANNOT, F_SMALL, style, panel_title, save,
                      apply_style, study_handles, STUDY_SHORT, GLABEL, fmt_num, fmt_p)
from plotting import DONOR_STUDY_COLORS as STUDY_COLORS

RES = "results/ageing_signature"
CTS = ["Cardiomyocyte", "Fibroblast"]
SCORED = list(CTS)      # cell types with an ageing signature (set in main); only these get a score and a strip panel
CT_LABEL = {"Cardiomyocyte": "Cardiomyocytes", "Fibroblast": "Fibroblasts"}
CTC = {ct: CT_COLORS[ct] for ct in CTS}
DISEASE = ["NICM", "ICM_noninfarcted", "ICM_infarcted"]          # groups with same-study healthy controls


def short(s):
    return STUDY_SHORT.get(s, "Other")


def load(ct):
    d = f"{RES}/{ct}"
    res = pd.read_csv(f"{d}/deseq2_age.csv", index_col=0)
    up = [g for g in open(f"{d}/signature_up.txt").read().split() if g]
    dn = [g for g in open(f"{d}/signature_down.txt").read().split() if g]
    don = pd.read_csv(f"{d}/donors_scored.csv", index_col=0)
    don["study"] = don.study.astype(str)
    # age-adjusted score for display: residual from score ~ age + study fitted on healthy reference donors
    don["score_age_adj"] = np.nan
    has = bool(up or dn)                      # without a signature there is no score to show
    if has:
        ref = don[don.group.eq("healthy") & don.z_reference.eq("own-study healthy") & don.score.notna()]
        fit = smf.ols("score ~ age + C(study)", ref).fit()
        ok = don.study.isin(set(ref.study)) & don.score.notna()
        don.loc[ok, "score_age_adj"] = don.score[ok] - fit.predict(don[ok])
    return dict(res=res, up=up, dn=dn, don=don, summary=json.load(open(f"{d}/summary.json")),
                loso=pd.read_csv(f"{d}/loso_transfer.csv"), dis=pd.read_csv(f"{d}/score_disease.csv"),
                zone=zone_contrast(don) if has else None)


def zone_contrast(don):
    """Infarct minus remote zone at equal age and study: one model on healthy, remote and infarct donors of
    studies with their own healthy donors (score ~ group + age + study), contrast infarct - remote."""
    J = don[don.group.isin(["healthy", "ICM_noninfarcted", "ICM_infarcted"]) & don.z_reference.eq("own-study healthy")
            & don.score.notna() & don.age.notna()].copy()
    J["g"] = pd.Categorical(J.group, ["healthy", "ICM_noninfarcted", "ICM_infarcted"])
    person = J["donor"].astype(str) if "donor" in J else pd.Series(J.index, index=J.index)
    fit = smf.ols("score ~ C(g) + age + C(study)", J)
    # one person can sit in both zones (step 11): cluster the errors on the person
    fit = fit.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(person)[0]}) if person.duplicated().any() else fit.fit()
    t = fit.t_test("C(g)[T.ICM_infarcted] - C(g)[T.ICM_noninfarcted] = 0")
    lo, hi = t.conf_int()[0]
    return dict(delta=float(t.effect[0]), ci_lo=float(lo), ci_hi=float(hi), p=float(t.pvalue),
                n_infarct=int(J.group.eq("ICM_infarcted").sum()), n_remote=int(J.group.eq("ICM_noninfarcted").sum()),
                n_healthy=int(J.group.eq("healthy").sum()))


# ─────────────────────────────────────────────────────────────────────────────────────────────
def volcano(ax, R, ct, letter):
    r = R["res"].dropna(subset=["pvalue"])
    y = -np.log10(r.pvalue.clip(lower=1e-300)); x = r.lfc_per_unit
    sig = r.padj.lt(0.05).fillna(False)
    ax.scatter(x[~sig], y[~sig], s=4, c=DIM, alpha=0.45, lw=0, rasterized=True)
    ax.scatter(x[sig], y[sig], s=16, c=CTC[ct], edgecolor=SURF, lw=0.4, zorder=3)
    left_labels = []                      # y of the gene labels on the left, to keep "q < 0.05" clear of them
    if sig.any():
        ax.axhline(y[sig].min(), color=INK, lw=0.7, ls=(0, (3, 3)))
    else:
        ax.text(0.5, 0.95, "no gene with q < 0.05", transform=ax.transAxes, ha="center", va="top", fontsize=F_ANNOT, color=INK)
    ymax = max(8.5, y.max() * 1.12)
    # leading genes: labels stacked in a column beside the points (up genes right, down genes left), with leaders
    top = r[sig].sort_values("pvalue").head(6)
    for side in (1, -1):
        t = top[np.sign(top.lfc_per_unit) == side].copy()
        t["y"] = -np.log10(t.pvalue); t = t.sort_values("y", ascending=False)
        ly, gap = [], ymax * 0.075
        for v in t.y:
            ly.append(min(v, ly[-1] - gap) if ly else min(v, ymax * 0.95))
        for (g, row), yl in zip(t.iterrows(), ly):
            xl = 0.86 if side > 0 else -0.55
            if side < 0: left_labels.append(yl)
            ax.annotate(g, (row.lfc_per_unit, row.y), xytext=(xl, yl), textcoords="data", ha="left" if side > 0 else "right",
                        va="center", fontsize=F_ANNOT, color=INK, style="italic",
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6),
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1, shrinkB=2))
    if sig.any():
        yf = y[sig].min()
        below = any(abs(v - (yf + 0.35)) < 0.5 for v in left_labels)      # a left-hand label sits where the text would go
        ax.text(-1.15, yf - 0.15 if below else yf + 0.15, "q < 0.05", fontsize=F_ANNOT, color=INK, va="top" if below else "bottom")
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(0, ymax)
    ax.set_xlabel("log2 fold change per decade", fontsize=F_AXLAB)
    ax.set_ylabel("−log10 p", fontsize=F_AXLAB)
    panel_title(ax, letter, f"{CT_LABEL[ct]}: age model")


def healthy_scatter(ax, R, ct, letter, key="score"):
    H = R["don"][R["don"].group.eq("healthy") & R["don"].score.notna()].copy()
    H["s"] = H.study.map(short)
    for s, g in H.groupby("s"):
        ax.scatter(g.age, g[key], s=26, c=STUDY_COLORS[s], edgecolor=SURF, lw=0.6, zorder=3 if s != "Other" else 2)
        if s != "Other" and len(g) >= 5:
            b, a = np.polyfit(g.age, g[key], 1); xs = np.array([g.age.min(), g.age.max()])
            ax.plot(xs, a + b * xs, color=STUDY_COLORS[s], lw=1.8, zorder=2, solid_capstyle="round")
    ax.axhline(0, color=GRID, lw=0.9, zorder=1)
    rho, p = spearmanr(H.age, H[key])
    ax.text(0.03, 0.97, f"pooled ρ = {rho:.2f}, {fmt_p(p)}", transform=ax.transAxes, ha="left", va="top", fontsize=F_ANNOT, color=INK)
    ax.set_xlim(5, 80); ax.set_ylim(-3.6, 4.3)
    ax.set_xlabel("Chronological age (years)", fontsize=F_AXLAB)
    ax.set_ylabel(f"{CT_LABEL[ct][:-1]} ageing score (healthy SD)", fontsize=F_AXLAB)
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    panel_title(ax, letter, f"{CT_LABEL[ct]}: healthy donors")


def transfer(ax, RR, letter):
    """Within-study Spearman of score with age, in-sample (hollow) vs out-of-fold (filled), per held-out study."""
    studies = ["KoeningNatCVR2022", "HeartCellAtlasNature2023", "SimonsonCellRep2023", "TuckerCirculation2020"]
    ys = np.arange(len(studies))[::-1].astype(float)
    for k, ct in enumerate(SCORED):
        D = RR[ct]["don"]; L = RR[ct]["loso"].set_index("held_out")
        for y, s in zip(ys, studies):
            H = D[D.study.eq(s) & D.group.eq("healthy")]
            r_in = spearmanr(H.age, H.score_insample)[0]; r_oof, p_oof = L.loc[s, "rho"], L.loc[s, "p"]
            yy = y + ((0.17 if k == 0 else -0.17) if len(SCORED) > 1 else 0)
            ax.plot([r_in, r_oof], [yy, yy], color=CTC[ct], lw=1.6, alpha=0.5, zorder=2)
            ax.scatter([r_in], [yy], s=40, facecolor=SURF, edgecolor=CTC[ct], lw=1.4, zorder=3)
            ax.scatter([r_oof], [yy], s=46, c=CTC[ct], edgecolor=SURF, lw=0.6, zorder=4)
            ax.text(1.04, yy, fmt_num(p_oof), fontsize=F_SMALL, va="center",
                    ha="left", color=INK, fontweight="600" if p_oof < 0.05 else "normal")
    n = {s: int(RR["Cardiomyocyte"]["loso"].set_index("held_out").loc[s, "n"]) for s in studies}
    ax.set_yticks(ys); ax.set_yticklabels([f"{STUDY_SHORT[s]}\n(n = {n[s]})" for s in studies], fontsize=F_SMALL)
    ax.axvline(0, color=INK, lw=0.7, ls=(0, (3, 3)))
    ax.set_xlim(-0.45, 1.32); ax.set_xticks([-0.4, 0, 0.4, 0.8]); ax.set_ylim(-0.6, len(studies) + 0.45)
    ax.text(1.04, len(studies) - 0.45, "p", fontsize=F_SMALL, ha="left", va="bottom", color=INK)
    ax.set_xlabel("Spearman ρ, score vs age, within study", fontsize=F_AXLAB)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    h = [plt.Line2D([], [], marker="o", ls="", mfc=SURF, mec=INK, label="in-sample"),
         plt.Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="out-of-fold")]
    h += [plt.Line2D([], [], marker="s", ls="", mfc=CTC[ct], mec=CTC[ct], label=CT_LABEL[ct]) for ct in SCORED]
    ax.legend(handles=h, loc="upper left", ncol=2, columnspacing=0.9, handletextpad=0.25, borderaxespad=0.1,
              frameon=True, facecolor="white", edgecolor="none", framealpha=1)   # opaque so the grid does not run through the labels
    panel_title(ax, letter, "Transfer to held-out studies")


def pooled_bars(ax, RR, letter):
    x = np.arange(len(SCORED))
    for k, ct in enumerate(SCORED):
        S = RR[ct]["summary"]
        ax.bar(k - 0.19, S["score_rho_insample"], 0.36, color=SURF, edgecolor=CTC[ct], lw=1.6)
        ax.bar(k + 0.19, S["score_rho_oof"], 0.36, color=CTC[ct])
        ax.text(k - 0.19, S["score_rho_insample"] + 0.02, f"{S['score_rho_insample']:.2f}", ha="center", fontsize=F_SMALL)
        ax.text(k + 0.19, S["score_rho_oof"] + 0.02, f"{S['score_rho_oof']:.2f}\n{fmt_p(S['score_p_oof'])}", ha="center",
                fontsize=F_SMALL, va="bottom")
    ax.set_xticks(x); ax.set_xticklabels([CT_LABEL[c] for c in SCORED], fontsize=F_TICK)
    if len(SCORED) == 1:
        ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(0, 0.92); ax.set_ylabel("Pooled Spearman ρ with age", fontsize=F_AXLAB)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    h = [plt.Rectangle((0, 0), 1, 1, fc=SURF, ec=INK, lw=1.2, label="in-sample"),
         plt.Rectangle((0, 0), 1, 1, fc=INK, label="out-of-fold")]
    ax.legend(handles=h, loc="upper right")
    panel_title(ax, letter, "In-sample vs out-of-fold")


def strip(ax, R, ct, letter):
    cats = ["healthy"] + DISEASE
    D = R["don"][R["don"].score_age_adj.notna() & R["don"].group.isin(cats)].copy()
    D["s"] = D.study.map(short)
    rng = np.random.default_rng(1)
    for i, c in enumerate(cats):
        g = D[D.group.eq(c)]
        xs = i + rng.uniform(-0.26, 0.26, len(g))
        ax.scatter(xs, g.score_age_adj, s=20, c=g.s.map(STUDY_COLORS), edgecolor=SURF, lw=0.5, zorder=3)
        ax.plot([i - 0.33, i + 0.33], [g.score_age_adj.mean()] * 2, color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
        ax.text(i, -3.45, f"n = {len(g)}", ha="center", fontsize=F_SMALL)
    ax.axhline(0, color=INK, lw=0.7, ls=(0, (3, 3)))
    # bracket: ICM (infarcted regions) against healthy donors at equal age and study (δ and p of step 17, as in the text)
    i0, i1, d = cats.index("healthy"), cats.index("ICM_infarcted"), R["dis"].set_index("group").loc["ICM_infarcted"]
    ax.plot([i0, i0, i1, i1], [2.95, 3.1, 3.1, 2.95], color=INK, lw=0.9)
    ax.text((i0 + i1) / 2, 3.2, f"δ {d.study_adj_delta_sd:+.2f}, {fmt_p(d.study_adj_p)}", ha="center", va="bottom", fontsize=F_SMALL,
            fontweight="600" if d.study_adj_p < 0.05 else "normal")
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([GLABEL[c].replace(" (", "\n(") for c in cats], fontsize=F_TICK)
    ax.set_xlim(-0.6, len(cats) - 0.4); ax.set_ylim(-3.7, 3.9)
    ax.set_ylabel(f"{CT_LABEL[ct]}\nage-adjusted score (healthy SD)", fontsize=F_AXLAB)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    panel_title(ax, letter, CT_LABEL[ct])


def figure_combined(RR):
    """The ageing signature (panels a-f) and the age-adjusted score per donor by diagnosis (panels g, h)."""
    if len(SCORED) < len(CTS):
        return
    fig = plt.figure(figsize=(FIG_W, 13.3), facecolor="white")
    outer = GridSpec(2, 1, figure=fig, left=0.07, right=0.975, top=0.982, bottom=0.075, hspace=0.2, height_ratios=[7.75, 3.9])
    top = outer[0].subgridspec(2, 3, wspace=0.38, hspace=0.34)
    bot = outer[1].subgridspec(1, 2, wspace=0.3)
    axs = [fig.add_subplot(top[i, j]) for i in range(2) for j in range(3)] + [fig.add_subplot(bot[0, j]) for j in range(2)]
    for ax in axs: style(ax)
    volcano(axs[0], RR["Cardiomyocyte"], "Cardiomyocyte", "a")
    volcano(axs[1], RR["Fibroblast"], "Fibroblast", "b")
    pooled_bars(axs[2], RR, "c")
    healthy_scatter(axs[3], RR["Cardiomyocyte"], "Cardiomyocyte", "d")
    healthy_scatter(axs[4], RR["Fibroblast"], "Fibroblast", "e")
    transfer(axs[5], RR, "f")
    strip(axs[6], RR["Cardiomyocyte"], "Cardiomyocyte", "g")
    strip(axs[7], RR["Fibroblast"], "Fibroblast", "h")
    fig.legend(handles=study_handles(STUDY_COLORS), loc="lower center", ncol=6, bbox_to_anchor=(0.52, -0.012))
    save(fig, "figures/figure4_ageing"); plt.close(fig)


def tables(RR):
    rows = []
    for ct in CTS:
        r = RR[ct]["res"].loc[RR[ct]["up"] + RR[ct]["dn"]].copy()
        r["direction"] = ["up"] * len(RR[ct]["up"]) + ["down"] * len(RR[ct]["dn"])
        r.insert(0, "cell_type", ct)
        rows.append(r[["cell_type", "direction", "baseMean", "lfc_per_unit", "lfcSE", "stat", "pvalue", "padj"]]
                    .rename(columns={"lfc_per_unit": "log2fc_per_decade"}).sort_values("pvalue"))
    os.makedirs("tables", exist_ok=True)
    pd.concat(rows).to_csv("tables/age_signature_genes.csv")
    dd = pd.concat([RR[ct]["dis"].assign(cell_type=ct) for ct in SCORED])
    dd.to_csv("tables/age_score_disease_models.csv", index=False)
    pd.DataFrame([dict(cell_type=ct, **RR[ct]["zone"]) for ct in SCORED]).to_csv("tables/age_score_infarct_vs_remote.csv", index=False)


def main():
    global RES, SCORED
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=RES, help="output folder of step 17")
    RES = ap.parse_args().res
    apply_style()
    RR = {ct: load(ct) for ct in CTS}
    SCORED = [ct for ct in CTS if RR[ct]["up"] or RR[ct]["dn"]]
    figure_combined(RR); tables(RR)
    print("wrote figures/figure4_ageing, tables/age_signature_genes.csv, tables/age_score_disease_models.csv, tables/age_score_infarct_vs_remote.csv")


if __name__ == "__main__":
    main()
