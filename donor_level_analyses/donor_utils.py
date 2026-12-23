"""
donor_utils.py — functions and settings shared by the donor-level analyses (steps 10 to 17).

Column names of the atlas metadata, the settings shared by the ageing signature (step 17) and the gene-programme
analysis (step 16), the PyDESeq2 wrapper, the gene filter, the zone-split profiles and the donor score.
"""
import os
import time

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

DONOR, STUDY = "donor", "study"
DISEASE = "disease_state_cons_lvl1"
CELLTYPE = "cell_type_pred_ensemble"
REGION_COL, SRC_COL = "anatomical_location_cons_lvl1", "source"
L_COUNTS = "counts"
QC = ["total_counts", "log1p_total_counts", "n_genes_by_counts", "pct_counts_mt", "pct_counts_ribo"]
CARRY = ["study", "sex", "age", "lvef", "bmi", "disease_state_cons_lvl1", "sample",
         "hypertension", "diabetes", "tobacco", "ethnicity", "weight", "height",
         "heart_weight", "lv_mass", "lvedd", "lvesd", "pwt", "lvmi"]

# donors and genes that enter the ageing signature and the gene-programme scores
MIN_NUCLEI = 50                 # nuclei of the cell type per donor profile
MIN_STUDY_DONORS = 3            # donors a study needs to be analysed
MIN_HEALTHY_PER_STUDY = 3       # healthy donors a study needs before it counts as carrying its own control
DETECT_FRAC = 0.5               # a gene is detected in a study when at least this fraction of its donors has counts
MIN_MEAN_COUNT = 10.0           # mean count over donors


def bh(p):
    p = np.asarray(p, float); q = np.full_like(p, np.nan); m = np.isfinite(p)
    if m.sum(): q[m] = multipletests(p[m], method="fdr_bh")[1]
    return q


def logcpm(counts):
    lib = counts.sum(axis=1).to_numpy()[:, None]
    return pd.DataFrame(np.log2(counts.to_numpy() / lib * 1e6 + 1), index=counts.index, columns=counts.columns)


def run_deseq2(counts, meta, design, coef, label="", n_cpus=None):
    """Wald test on one design-matrix column (`coef` is matched against design-matrix column names)."""
    try:
        from pydeseq2.dds import DeseqDataSet
        from pydeseq2.ds import DeseqStats
    except ImportError as err:
        raise SystemExit(f"PyDESeq2 is needed for this step ({err})")
    t0 = time.time()
    md = meta.copy()
    for c in md.columns:
        if md[c].dtype == object: md[c] = md[c].astype(str)
    dds = DeseqDataSet(counts=counts.astype(int), metadata=md, design=design, quiet=True, n_cpus=n_cpus)
    dds.deseq2()
    cols = list(dds.obsm["design_matrix"].columns)
    hits = [c for c in cols if c == coef or c.startswith(coef)]
    if len(hits) != 1: raise SystemExit(f"coef {coef!r} ambiguous/absent in design columns {cols}")
    v = np.zeros(len(cols)); v[cols.index(hits[0])] = 1.0
    st = DeseqStats(dds, contrast=v, quiet=True, n_cpus=n_cpus); st.summary()
    r = st.results_df.copy(); r.index.name = "gene"
    r["padj_bh"] = bh(r.pvalue)   # BH over all tested genes (DESeq2's padj uses independent filtering)
    print(f"    DESeq2 {label}: n={len(md)}, design {design}, coef {hits[0]}, {int((r.padj < 0.05).sum())} genes padj<0.05, "
          f"{int((r.pvalue < 0.01).sum())} p<0.01  [{time.time()-t0:.0f}s]")
    return r


def gene_universe(counts, study, min_study_donors=MIN_STUDY_DONORS, detect_frac=DETECT_FRAC, min_mean_count=MIN_MEAN_COUNT):
    """Detected in >= detect_frac of donors in EVERY study, and mean count >= min_mean_count."""
    ns = study.value_counts()
    sub = counts.loc[study.isin(ns[ns >= min_study_donors].index)]
    st = study.loc[sub.index]
    det = (sub > 0).groupby(st).mean()
    u = (det >= detect_frac).all(axis=0) & (sub.mean(axis=0) >= min_mean_count)
    return list(counts.columns[u]), int(det.shape[0])


def add_zone_split(cache_ct, meta, counts, min_nuclei=MIN_NUCLEI):
    """Swap each pooled multi-zone donor for its per-diagnosis profiles (index '<donor>|<diagnosis>'). Column
    'donor' keeps the person, so models that see both zones of one donor can cluster on it."""
    f = os.path.join(cache_ct, "zone_split_sum_counts.npz")
    if not os.path.isfile(f):
        raise RuntimeError(f"{f} missing: run 11_zone_split_pseudobulk.py first")
    z = np.load(f, allow_pickle=True)
    X = pd.DataFrame(z["X"], index=z["index"].astype(str), columns=z["genes"].astype(str))[counts.columns]
    m = pd.read_csv(os.path.join(cache_ct, "zone_split_meta.csv"), index_col=0)
    m.index = m.index.astype(str); m = m.reindex(X.index)
    for c in ("age", "n_cells"):
        m[c] = pd.to_numeric(m[c], errors="coerce")
    m[STUDY] = m[STUDY].astype(str)
    m["group"] = m[DISEASE].astype(str)
    m["log10_nuclei"] = np.log10(m.n_cells.clip(lower=1))
    ok = m.n_cells.ge(min_nuclei) & m.age.notna() & m.sex.notna() & m[STUDY].isin(set(meta[STUDY]))
    m, X = m[ok], X[ok.values]
    pooled = [d for d in sorted(set(m.donor)) if d in meta.index]
    meta = pd.concat([meta.drop(pooled).assign(donor=lambda t: t.index), m])
    counts = pd.concat([counts.drop(pooled), X])
    print(f"  zone split: {pooled} -> {list(m.index)}")
    return meta, counts


def healthy_reference_z(lcpm, meta, min_h):
    """Per gene: centre on the donor's own-study healthy mean, scale by the pooled within-study healthy SD,
    Studies with < min_h healthy donors have no within-study reference; their donors are centred
    on the pooled healthy mean and flagged, because study and diagnosis cannot be separated there."""
    hl = meta.group.eq("healthy")
    nh = meta.loc[hl, STUDY].value_counts(); ref_st = nh[nh >= min_h].index
    hidx = meta.index[hl & meta[STUDY].isin(ref_st)]
    if len(hidx) - len(ref_st) < 5:
        raise RuntimeError(f"only {len(hidx)} healthy reference donors in {len(ref_st)} studies")
    st = meta.loc[hidx, STUDY]
    mu = lcpm.loc[hidx].groupby(st).mean()
    resid = lcpm.loc[hidx] - mu.loc[st].to_numpy()
    sd = np.sqrt((resid ** 2).sum() / (len(hidx) - len(ref_st))).replace(0, np.nan)
    has = meta[STUDY].isin(ref_st).to_numpy()
    centre = np.tile(lcpm.loc[hidx].mean().to_numpy(), (len(meta), 1))
    centre[has] = mu.loc[meta[STUDY][has]].to_numpy()
    Z = ((lcpm - centre) / sd).fillna(0)
    return Z, pd.Series(np.where(has, "own-study healthy", "pooled healthy"), index=meta.index)


def raw_score(Z, up, dn):
    out = pd.Series(0.0, index=Z.index)
    if up:
        out = out + Z[up].mean(axis=1)
    if dn:
        out = out - Z[dn].mean(axis=1)
    return out


def in_sd(raw, meta, refset):
    """Raw score -> units of the pooled within-study SD of that score among healthy reference donors."""
    h = raw[refset]; r = h - h.groupby(meta[STUDY][refset]).transform("mean")
    sd = float(np.sqrt((r ** 2).sum() / max(len(h) - meta[STUDY][refset].nunique(), 1)))
    return raw / sd if sd > 0 else raw * np.nan


def ols_effect(formula, d, term="is_g"):
    """Coefficient, p and 95% CI of one term; NaNs when the model cannot be fitted."""
    try:
        m = smf.ols(formula, d).fit(); lo, hi = m.conf_int().loc[term]
        return float(m.params[term]), float(m.pvalues[term]), float(lo), float(hi)
    except Exception:
        return np.nan, np.nan, np.nan, np.nan
