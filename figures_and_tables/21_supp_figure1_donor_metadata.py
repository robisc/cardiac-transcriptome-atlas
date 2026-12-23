#!/usr/bin/env python
"""
21_supp_figure1_donor_metadata.py — Supplementary Figure 1: the donor metadata carried by the atlas beyond the analysed variables.

Age, sex, diagnosis, anatomical location and cell source are recorded for all 182 donors and were used in the analyses.
The harmonised metadata hold many further clinical variables that only some studies report. This figure shows which
study reports which variable and for how many donors (a, b), and the values of the most complete ones (c-f).

    python figures_and_tables/21_supp_figure1_donor_metadata.py

Reads   data/adata_obs_ensemble.parquet (cell-level metadata of the atlas)
Writes  figures/supp_figure1_donor_metadata.{png,pdf,svg}
        tables/donor_metadata_availability.csv   donors with a value, per variable and study

A donor counts for a variable when any of its cells carries a value. Values are shown as harmonised from the publications;
LVEF given as a range (two donors) is plotted at the midpoint of the range.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plotting import (FIG_W, DIM, SURF, INK, GRID, F_TICK, F_AXLAB, F_PANEL, F_SMALL, STUDY_COLORS, PARQUET, style,
                      panel_title, save, apply_style)

OUT = "figures/supp_figure1_donor_metadata"
TABLE = "tables/donor_metadata_availability.csv"
BLUE = "#2a78d6"
SEQ_B = LinearSegmentedColormap.from_list("b", ["#e9ebe7", "#b9d3f3", "#6da7ec", "#2a78d6", "#0d366b"])
EMPTY = "#f3f3f0"
MISSING = {"nan", "NaN", "None", "NA", "na", "N/A", "n/a", "", "unknown", "Unknown", "<NA>", "--", "UNK", "No echo", "Could not locate"}

# the 18 studies by number of donors (descending), named by first author as in the manuscript
STUDIES = {"KoeningNatCVR2022": "Koenig 2022", "ChaffinNature2022": "Chaffin 2022", "KuppeNature2022": "Kuppe 2022",
           "HeartCellAtlasNature2023": "Kanemaru 2023", "SimonsonCellRep2023": "Simonson 2023",
           "WangNatureCellBiology2020": "Wang 2020", "TuckerCirculation2020": "Tucker 2020", "RaoBasicResCardiol2021": "Rao 2021",
           "CoddenCardioCVMed2022": "Codden 2022", "NicinNatCVR2022": "Nicin 2022", "LarsonBMCMedGen2021": "Larson 2021",
           "EraslanScience2022": "Eraslan 2022", "SelewaNatComm2023": "Selewa 2023", "BoonSimCirculation2021": "Sim 2021",
           "HanNature2020": "Han 2020", "HockerSciAdv2022": "Hocker 2021", "HeGenomeBiology2020": "He 2020",
           "TabulaSapiensScience2022": "Tabula Sapiens 2022"}

# variable groups: (label, columns of the metadata table); a donor counts when any of the columns has a value
GROUPS = [
    ("Cardiac function and structure", [
        ("Left-ventricular ejection fraction", ["lvef"]), ("Cardiac output", ["CO"]),
        ("LV end-diastolic diameter", ["lvedd"]), ("LV end-systolic diameter", ["lvesd"]),
        ("Posterior wall thickness", ["pwt"]), ("Septal thickness", ["ivs"]), ("Heart weight", ["heart_weight"]),
        ("LV mass and mass index", ["lv_mass", "lvmi"]), ("Left atrial size", ["la_size"]), ("Aortic diameter", ["aorta"]),
        ("Late gadolinium enhancement", ["lge_mri"]), ("Mitral regurgitation", ["mr"]), ("Valve disease", ["valve_disease"]),
        ("Arrhythmias", ["arrhythmias"])]),
    ("Body measures", [
        ("Body-mass index", ["bmi"]), ("Height and weight", ["height", "weight"]), ("Girth", ["girth"])]),
    ("Comorbidities and treatment", [
        ("Hypertension", ["hypertension"]), ("Diabetes", ["diabetes"]), ("Tobacco use", ["tobacco"]),
        ("Other conditions", ["other_conditions"]), ("Medication", ["meds"]), ("Blood pressure", ["systolic_bp", "diastolic_bp"]),
        ("Creatinine", ["creatinine"]), ("Implanted defibrillator", ["icd"])]),
    ("Disease detail", [
        ("Heart-failure aetiology", ["HF_etiology"]), ("Cardiomyopathy gene variant", ["cardiomyopathy_mutation"]),
        ("Infarct location", ["infarction_location"]), ("Days after infarction", ["days_postmi"]), ("Histopathology", ["pathology"])]),
    ("Donor and sample", [
        ("Ethnicity", ["ethnicity"]), ("Cause of death", ["death_category2"]), ("Mode of death", ["death_category1"]),
        ("Vital status", ["alive"]), ("Ischaemic time", ["ischemic_time"]), ("Sequencing chemistry", ["sequencing_version"])]),
]
DIAG = {"healthy": "Healthy", "NICM": "NICM", "ICM_infarcted": "ICM", "ICM_noninfarcted": "ICM", "HCM": "HCM", "AS": "AS"}
DIAG_ORDER = ["Healthy", "NICM", "ICM", "HCM", "AS"]


def load():
    cols = sorted({c for _, rows in GROUPS for _, cs in rows for c in cs})
    d = pq.read_table(PARQUET, columns=["donor", "study", "disease_state_cons_lvl1"] + cols).to_pandas()
    u = d.drop_duplicates().copy()                               # one row per donor and combination of values
    for c in u.columns:
        u[c] = u[c].astype(str)
    u[cols] = u[cols].where(~u[cols].isin(MISSING))
    assert set(u.study) == set(STUDIES), set(u.study) ^ set(STUDIES)
    return u


def availability(u):
    """Donors with a value, per variable (rows, in display order) and study (columns)."""
    out = {}
    for _, rows in GROUPS:
        for label, cs in rows:
            has = u[u[cs].notna().any(axis=1)]
            out[label] = has.groupby("study").donor.nunique().reindex(list(STUDIES)).fillna(0).astype(int)
    return pd.DataFrame(out).T


def donor_values(u, col):
    """One numeric value per donor, with the donor's study and diagnosis (ICM zones are one diagnosis here)."""
    v = u.dropna(subset=[col]).drop_duplicates(["donor", col]).copy()

    def num(s):                                                  # "15–20" -> 17.5
        parts = [float(p) for p in str(s).replace("–", "-").split("-") if p.strip()]
        return float(np.mean(parts))
    v["x"] = v[col].map(num)
    v = v.groupby("donor").agg(x=("x", "mean"), study=("study", "first"), dx=("disease_state_cons_lvl1", "first")).reset_index()
    v["dx"] = v.dx.map(DIAG); v["s"] = v.study.map(STUDIES).where(lambda s: s.isin(STUDY_COLORS), "Other")
    return v


def matrix(ax, axb, A, n_study):
    y, yt, yl = 0.0, [], []
    for g, rows in GROUPS:
        ax.text(0, y + 0.5, g, ha="left", va="center", fontsize=F_TICK, fontweight="bold", color=INK)
        y += 1
        for label, _ in rows:
            for j, s in enumerate(STUDIES):
                n = int(A.loc[label, s]); frac = n / n_study[s]
                if n == 0:
                    ax.add_patch(plt.Rectangle((j, y), 0.94, 0.88, facecolor=EMPTY, edgecolor="none", zorder=1))
                    continue
                ax.add_patch(plt.Rectangle((j, y), 0.94, 0.88, facecolor=SEQ_B(0.22 + 0.68 * frac), edgecolor=SURF, lw=0.8, zorder=2))
                ax.text(j + 0.47, y + 0.46, str(n), ha="center", va="center", fontsize=F_SMALL, color="white" if frac > 0.55 else INK, zorder=3)
            tot = int(A.loc[label].sum())
            axb.barh(y + 0.44, tot, height=0.62, color=BLUE, zorder=3)
            axb.text(tot + 4, y + 0.46, str(tot), ha="left", va="center", fontsize=F_SMALL, color=INK)
            yt.append(y + 0.44); yl.append(label); y += 1
        y += 0.35
    y -= 0.35
    for a in (ax, axb):
        a.set_ylim(y, -0.05)
    ax.set_xlim(-0.05, len(STUDIES)); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=F_TICK)
    ax.xaxis.tick_top(); ax.set_xticks([j + 0.47 for j in range(len(STUDIES))])
    ax.set_xticklabels([f"{name} ({n_study[s]})" for s, name in STUDIES.items()], rotation=45, ha="left", rotation_mode="anchor", fontsize=F_TICK)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    style(axb)
    axb.set_yticks([]); axb.spines["left"].set_visible(False)
    axb.set_xlim(0, 182); axb.set_xticks([0, 50, 100, 150]); axb.xaxis.grid(True, color=GRID, lw=0.8)
    axb.set_xlabel("Donors with a value\n(of 182)", fontsize=F_AXLAB, labelpad=6)


def strip(ax, v, letter, ylabel):
    cats = [c for c in DIAG_ORDER if c in set(v.dx)]
    rng = np.random.default_rng(1)
    for i, c in enumerate(cats):
        g = v[v.dx.eq(c)]
        ax.scatter(i + rng.uniform(-0.26, 0.26, len(g)), g.x, s=20, c=g.s.map(STUDY_COLORS), edgecolor=SURF, lw=0.5, zorder=3)
        ax.plot([i - 0.33, i + 0.33], [g.x.mean()] * 2, color=INK, lw=2.2, zorder=4, solid_capstyle="butt")
    lo, hi = ax.get_ylim(); span = hi - lo
    ax.set_ylim(lo - 0.14 * span, hi + 0.04 * span)
    for i, c in enumerate(cats):
        ax.text(i, lo - 0.125 * span, f"{int(v.dx.eq(c).sum())}", ha="center", va="bottom", fontsize=F_SMALL)
    ax.set_xlim(-0.6, len(cats) - 0.4)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats, fontsize=F_TICK, rotation=32, ha="right", rotation_mode="anchor")
    ax.set_ylabel(ylabel, fontsize=F_AXLAB); ax.yaxis.grid(True, color=GRID, lw=0.6)
    panel_title(ax, letter)


def yes_no(ax, u, letter):
    items = [("Hypertension", "hypertension"), ("Diabetes", "diabetes"), ("Tobacco use", "tobacco")]
    for i, (label, col) in enumerate(items):
        v = u.dropna(subset=[col]).drop_duplicates("donor")
        assert v.donor.nunique() == u.dropna(subset=[col]).drop_duplicates(["donor", col]).shape[0], col   # one value per donor
        yes, no = int(v[col].eq("True").sum()), int(v[col].eq("False").sum())
        ax.barh(i, yes, height=0.6, color=BLUE, edgecolor=SURF, lw=1.2, zorder=3)
        ax.barh(i, no, left=yes, height=0.6, color=DIM, edgecolor=SURF, lw=1.2, zorder=3)
        ax.text(yes / 2, i, str(yes), ha="center", va="center", fontsize=F_SMALL, color="white", zorder=4)
        ax.text(yes + no / 2, i, str(no), ha="center", va="center", fontsize=F_SMALL, color=INK, zorder=4)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([k for k, _ in items], fontsize=F_TICK)
    ax.set_ylim(len(items) - 0.45, -1.15); ax.set_xlim(0, 85)
    ax.set_xlabel("Donors with a record", fontsize=F_AXLAB, labelpad=6); ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.legend(handles=[Patch(facecolor=BLUE, label="Yes"), Patch(facecolor=DIM, label="No")], loc="upper right", ncol=2,
              handlelength=0.9, handleheight=0.9, bbox_to_anchor=(1.0, 1.02), borderpad=0.1)
    panel_title(ax, letter)


def main():
    apply_style()
    u = load()
    n_study = u.groupby("study").donor.nunique()
    assert n_study.sum() == u.donor.nunique() == 182
    A = availability(u)
    os.makedirs(os.path.dirname(TABLE), exist_ok=True)
    A.rename(columns=STUDIES).assign(donors=A.sum(axis=1)).rename_axis("variable").to_csv(TABLE)

    n_units = sum(len(r) + 1 for _, r in GROUPS) + 0.35 * (len(GROUPS) - 1)
    ROW, TOP, GAP, BOT_H, BOT = 0.215, 1.55, 1.25, 2.25, 1.2      # inches: row height, column labels, gap, lower panels, bottom margin
    mat_h = n_units * ROW
    H = TOP + mat_h + GAP + BOT_H + BOT
    fig = plt.figure(figsize=(FIG_W, H), facecolor="white")
    fx, fy = lambda x: x / FIG_W, lambda y: y / H
    m_left, col_w = 3.0, 0.365
    y_mat = BOT + BOT_H + GAP
    ax = fig.add_axes([fx(m_left), fy(y_mat), fx(col_w * len(STUDIES)), fy(mat_h)])
    axb = fig.add_axes([fx(m_left + col_w * len(STUDIES) + 0.2), fy(y_mat), fx(FIG_W - 0.42 - (m_left + col_w * len(STUDIES) + 0.2)), fy(mat_h)])
    matrix(ax, axb, A, n_study)
    fig.text(fx(0.12), fy(y_mat + mat_h + 0.06), "a", fontsize=F_PANEL, fontweight="600", ha="left", va="bottom")
    fig.text(axb.get_position().x0, fy(y_mat + mat_h + 0.06), "b", fontsize=F_PANEL, fontweight="600", ha="left", va="bottom")
    # key for the tile colour
    cax = fig.add_axes([fx(m_left), fy(y_mat - 0.32), fx(1.6), fy(0.11)])
    cax.imshow(np.linspace(0, 1, 100)[None, :], aspect="auto", cmap=LinearSegmentedColormap.from_list("k", [SEQ_B(0.22), SEQ_B(0.9)]), extent=(0, 100, 0, 1))
    cax.set_yticks([]); cax.set_xticks([0, 50, 100]); cax.tick_params(labelsize=F_SMALL, length=2)
    for s in cax.spines.values():
        s.set_visible(False)
    fig.text(fx(m_left + 1.75), fy(y_mat - 0.265), "% of the study's donors with a value; numbers are donors", fontsize=F_SMALL, ha="left", va="center")

    xs, ws = [0.85, 3.55, 6.25, 9.15], [1.95, 1.95, 1.35, 2.05]
    axes = [fig.add_axes([fx(x), fy(BOT), fx(w), fy(BOT_H)]) for x, w in zip(xs, ws)]
    for a in axes:
        style(a)
    lvef, bmi, hw = donor_values(u, "lvef"), donor_values(u, "bmi"), donor_values(u, "heart_weight")
    strip(axes[0], lvef, "c", "LVEF (%)")
    strip(axes[1], bmi, "d", "Body-mass index (kg/m²)")
    strip(axes[2], hw, "e", "Heart weight (g)")
    yes_no(axes[3], u, "f")
    shown = set(lvef.s) | set(bmi.s) | set(hw.s)
    h = [Line2D([], [], marker="o", ls="", ms=7, mfc=STUDY_COLORS[k], mec=SURF, label=k) for k in STUDY_COLORS if k in shown]
    fig.legend(handles=h, loc="lower left", ncol=len(h), bbox_to_anchor=(fx(0.85), fy(0.05)))
    save(fig, OUT); plt.close(fig)
    print(f"wrote {OUT}.{{png,pdf,svg}} and {TABLE}")
    print(A.assign(donors=A.sum(axis=1), studies=(A > 0).sum(axis=1))[["donors", "studies"]].to_string())
    for name, v in [("LVEF", lvef), ("BMI", bmi), ("heart weight", hw)]:
        print(name, len(v), "donors;", v.groupby("dx").x.agg(["count", "mean"]).round(1).to_dict("index"))


if __name__ == "__main__":
    main()
