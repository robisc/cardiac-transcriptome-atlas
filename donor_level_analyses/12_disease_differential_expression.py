#!/usr/bin/env python
"""
12_disease_differential_expression.py — donor-level differential expression of each diagnosis against healthy donors.

One PyDESeq2 model per cell type on donor pseudobulk, with every diagnosis and every study:

    ~ study + sex + diagnosis

All healthy donors enter; each diagnosis is one coefficient against healthy, tested with a Wald test. A diagnosis
whose coefficient cannot be separated from a study (aortic stenosis: one study with no other group) is left out of
the joint model and compared pooled (~ sex + condition) against all healthy donors.

A gene is called at padj < 0.05 and |log2FC| > 0.5. The core disease signature of a cell type is the set of genes
called, with the same sign, in non-ischaemic cardiomyopathy and in non-infarcted and infarcted tissue of
ischaemic cardiomyopathy.

    python donor_level_analyses/12_disease_differential_expression.py [--cell-types Cardiomyocyte ...]

Donors sampled in both ICM zones enter as one profile per zone (step 11); a given contrast never sees the same
donor twice.

Reads   results/donor_pseudobulk/<cell type>/   (steps 10 and 11)
Writes  results/disease_de/<cell type>/<contrast>_joint.csv (or <contrast>_pooled.csv), summary_counts.csv,
        core_three_controlled.json, summary.json
"""

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats

from donor_utils import run_deseq2, gene_universe, add_zone_split

warnings.filterwarnings("ignore")

DISEASES = ["NICM", "ICM_noninfarcted", "ICM_infarcted", "HCM", "AS"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="./results/donor_pseudobulk", help="donor pseudobulk of steps 10 and 11")
    p.add_argument("--out", default="./results/disease_de")
    p.add_argument("--cell-types", nargs="*", default=None)
    p.add_argument("--min-nuclei", type=int, default=10, help="nuclei of the cell type per donor profile")
    p.add_argument("--padj", type=float, default=0.05)
    p.add_argument("--lfc", type=float, default=0.5)
    p.add_argument("--n-cpus", type=int, default=None)
    return p.parse_args()


def load(cache, ct, a):
    d = os.path.join(cache, ct.replace(" ", "_"))
    z = np.load(os.path.join(d, "donor_sum_counts.npz"), allow_pickle=True)
    counts = pd.DataFrame(z["X"], index=z["index"].astype(str), columns=z["genes"].astype(str))
    meta = pd.read_csv(os.path.join(d, "donor_meta.csv"), index_col=0)
    meta.index = meta.index.astype(str); meta = meta.reindex(counts.index)
    meta["n_cells"] = pd.to_numeric(meta.n_cells, errors="coerce")
    meta["group"] = meta.disease_state_cons_lvl1.astype(str)
    meta["study"] = meta.study.astype(str)
    ok = meta.n_cells.ge(a.min_nuclei) & meta.sex.notna()
    meta, counts = meta[ok], counts[ok.values]
    uni, _ = gene_universe(counts, meta.study)              # gene filter on one profile per donor, as for the ageing signature
    counts = counts[uni]
    # donors sampled in both ICM zones: one profile per zone (step 11) instead of the pooled one
    meta, counts = add_zone_split(d, meta, counts, a.min_nuclei)
    return counts, meta


def fit(counts, meta, design, a, label):
    meta = meta.copy()
    meta["condition"] = np.where(meta.group.eq("healthy"), "a_healthy", "b_disease")
    if meta.sex.nunique() < 2:
        design = design.replace(" + sex", "")
    r = run_deseq2(counts.loc[meta.index], meta[["study", "sex", "condition"]], design, "condition", label=label, n_cpus=a.n_cpus)
    return r[["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]]


def called(r, a):
    return r[(r.padj < a.padj) & (r.log2FoldChange.abs() > a.lfc)]


def estimable_groups(m):
    """Diagnoses whose coefficient is identified in ~ study + sex + diagnosis (not aliased with a study)."""
    groups = [g for g in DISEASES if m.grp.eq(g).any()]
    while True:
        X = pd.concat([pd.Series(1.0, index=m.index, name="i"), pd.get_dummies(m.study, drop_first=True, dtype=float),
                       pd.get_dummies(m.grp, dtype=float)[groups]], axis=1)
        if m.sex.nunique() > 1:
            X["sex"] = (m.sex == m.sex.iloc[0]).astype(float)
        rk = np.linalg.matrix_rank(X.to_numpy())
        bad = [g for g in groups if np.linalg.matrix_rank(X.drop(columns=g).to_numpy()) == rk]   # column in the span of the others
        if not bad:
            return groups, m, rk == X.shape[1]
        groups = [g for g in groups if g not in bad]
        m = m[~m.grp.isin(bad)]


def run_cell_type_joint(ct, a):
    """All diagnoses and all studies in one model: ~ study + sex + diagnosis, one Wald test per diagnosis."""
    counts, meta = load(a.cache, ct, a)
    out = os.path.join(a.out, ct.replace(" ", "_")); os.makedirs(out, exist_ok=True)
    hl = meta[meta.group.eq("healthy")]
    present = [g for g in DISEASES if meta.group.eq(g).sum() >= 3]
    rows = []
    if len(hl) < 3 or not present:
        return rows, list(counts.columns)
    m = meta[meta.group.isin(["healthy"] + present)].copy()
    m["grp"] = np.where(m.group.eq("healthy"), "0healthy", m.group)
    groups, mj, full = estimable_groups(m)
    if groups and not full:
        raise RuntimeError("design not of full rank after removing aliased diagnoses")
    if groups:
        design = "~ study + sex + grp" if mj.sex.nunique() > 1 else "~ study + grp"
        t0 = time.time()
        dds = DeseqDataSet(counts=counts.loc[mj.index].astype(int), metadata=mj[["study", "sex", "grp"]].astype(str),
                           design=design, quiet=True, n_cpus=a.n_cpus)
        dds.deseq2()
        cols = list(dds.obsm["design_matrix"].columns)
        print(f"    joint {ct}: {len(mj)} profiles, {mj.study.nunique()} studies, design {design}, "
              f"diagnoses {groups}  [{time.time() - t0:.0f}s]")
        for g in groups:
            c = [x for x in cols if x.endswith(f"[T.{g}]")]
            assert len(c) == 1, cols
            v = np.zeros(len(cols)); v[cols.index(c[0])] = 1.0
            st = DeseqStats(dds, contrast=v, quiet=True, n_cpus=a.n_cpus); st.summary()
            r = st.results_df[["baseMean", "log2FoldChange", "lfcSE", "stat", "pvalue", "padj"]].copy(); r.index.name = "gene"
            r.to_csv(os.path.join(out, f"{g}_joint.csv"))
            cl = called(r, a); dis = mj[mj.grp.eq(g)]
            own = sorted(s for s in set(dis.study) if (mj.study.eq(s) & mj.grp.eq("0healthy")).any())
            rows.append(dict(cell_type=ct, contrast=g, design="joint", studies=",".join(sorted(set(dis.study))),
                             studies_healthy=",".join(sorted(set(mj[mj.grp.eq("0healthy")].study))),
                             studies_own_controls=",".join(own), n_disease=len(dis), n_healthy=int(mj.grp.eq("0healthy").sum()),
                             genes_tested=int(r.padj.notna().sum()), n_sig=len(cl), n_up=int((cl.log2FoldChange > 0).sum()),
                             n_down=int((cl.log2FoldChange < 0).sum())))
    for g in [x for x in present if x not in groups]:          # aliased with a study: pooled comparison, flagged
        mm = pd.concat([hl, meta[meta.group.eq(g)]])
        r = fit(counts, mm, "~ sex + condition", a, f"{ct} {g} pooled")
        r.to_csv(os.path.join(out, f"{g}_pooled.csv")); cl = called(r, a)
        rows.append(dict(cell_type=ct, contrast=g, design="pooled", studies=",".join(sorted(set(mm[mm.group.eq(g)].study))),
                         studies_healthy=",".join(sorted(set(hl.study))), studies_own_controls="", n_disease=int(mm.group.eq(g).sum()),
                         n_healthy=len(hl), genes_tested=int(r.padj.notna().sum()), n_sig=len(cl),
                         n_up=int((cl.log2FoldChange > 0).sum()), n_down=int((cl.log2FoldChange < 0).sum())))
    return rows, list(counts.columns)


def core_three_controlled(a, cts):
    """Genes called with the same sign in NICM, non-infarcted and infarcted ICM."""
    out = {}
    for ct in cts:
        d = os.path.join(a.out, ct.replace(" ", "_")); per = {}
        for g in ["NICM", "ICM_noninfarcted", "ICM_infarcted"]:
            f = os.path.join(d, f"{g}_joint.csv")
            if not os.path.isfile(f):
                break
            per[g] = called(pd.read_csv(f, index_col=0), a).log2FoldChange
        if len(per) < 3:
            continue
        common = set.intersection(*[set(v.index) for v in per.values()])
        lfc = pd.DataFrame({g: v.reindex(sorted(common)) for g, v in per.items()})
        conc = lfc[np.sign(lfc).nunique(axis=1) == 1]
        out[ct] = dict(n_all_three=len(common), n_core=len(conc), up=sorted(conc.index[conc.iloc[:, 0] > 0]),
                       down=sorted(conc.index[conc.iloc[:, 0] < 0]), lfc={k: [round(x, 3) for x in v] for k, v in conc.iterrows()})
    json.dump(out, open(os.path.join(a.out, "core_three_controlled.json"), "w"), indent=1)
    return {ct: dict(n_core=v["n_core"], up=len(v["up"]), down=len(v["down"])) for ct, v in out.items()}


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    cts = a.cell_types or sorted(x.replace("_", " ") for x in os.listdir(a.cache)
                                 if os.path.isfile(os.path.join(a.cache, x, "donor_sum_counts.npz")))
    rows = []
    for ct in cts:
        print(f"\n=== {ct}")
        try:
            r, _ = run_cell_type_joint(ct, a); rows += r
        except Exception as e:                       # rare cell types can fail the gene filter
            print(f"  SKIPPED {ct}: {e}")
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "summary_counts.csv"), index=False)
    summ = dict(settings=vars(a), counts=rows)
    summ["core_three_controlled"] = core_three_controlled(a, cts)
    json.dump(summ, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    print(f"\ndone in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
