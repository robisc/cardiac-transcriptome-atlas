#!/usr/bin/env python
"""
17_ageing_signature.py — ageing signature and donor-level ageing score per cell type.

Donor pseudobulk of raw counts (step 10, with the zone-split profiles of step 11): PyDESeq2 with age entered
continuously, fitted on the healthy donors (~ study + sex + age); the signature (genes at q < 0.05, by direction);
a donor score; leave-one-study-out scoring; and the score of each diagnosis against healthy donors.

    python donor_level_analyses/17_ageing_signature.py

Scoring: log2 CPM, every gene z-scored against the healthy donors of the donor's own study, mean z of the genes
that increase with age minus mean z of the genes that decrease, in units of the SD among healthy donors
(healthy SD). Every donor of a discovery study is scored out-of-fold with the signature of the model that never
saw that study. Chronological age is a covariate in every disease model.

Reads   results/donor_pseudobulk/<cell_type>/   donor_sum_counts.npz, donor_meta.csv, zone_split_*
Writes  results/ageing_signature/
  summary_all_celltypes.csv        one row per cell type: donors, genes tested, signature size, score-vs-age rho
  signature_all_celltypes.csv      long: cell_type, gene, direction, lfc_per_unit, stat, pvalue, padj
  score_disease_all_celltypes.csv  long version of the per-cell-type tables
  manifest.json                    settings, filters of the pseudobulk, failures
  <cell_type>/
     deseq2_age.csv                every tested gene with its statistics (lfc_per_unit: log2 fold change per decade)
     signature_up.txt, signature_down.txt
     donors_scored.csv             every donor: score (out-of-fold, healthy SD), score_insample, score_signature
                                   (the fold that scored it), z_reference, study, group
     score_disease.csv             score per diagnosis against healthy donors, age as covariate: pooled and
                                   study-adjusted (with 95% CI)
     loso_transfer.csv             held-out study, n, rho, p
     summary.json
"""

import argparse
import json
import os
import time
import traceback
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from donor_utils import (STUDY, DISEASE, MIN_NUCLEI, MIN_STUDY_DONORS, MIN_HEALTHY_PER_STUDY, DETECT_FRAC, MIN_MEAN_COUNT,
                         run_deseq2, logcpm, gene_universe, add_zone_split, healthy_reference_z, raw_score, in_sd, ols_effect)

warnings.filterwarnings("ignore")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default="./results/donor_pseudobulk", help="donor pseudobulk of steps 10 and 11")
    p.add_argument("--out", default="./results/ageing_signature")
    p.add_argument("--cell-types", nargs="*", default=["Cardiomyocyte", "Fibroblast"])
    p.add_argument("--min-nuclei", type=int, default=MIN_NUCLEI)
    p.add_argument("--min-study-donors", type=int, default=MIN_STUDY_DONORS)
    p.add_argument("--detect-frac", type=float, default=DETECT_FRAC)
    p.add_argument("--min-mean-count", type=float, default=MIN_MEAN_COUNT)
    p.add_argument("--fdr", type=float, default=0.05)
    p.add_argument("--n-cpus", type=int, default=None)
    p.add_argument("--min-healthy-per-study", type=int, default=MIN_HEALTHY_PER_STUDY,
                   help="healthy donors a study needs before it counts as carrying its own control")
    return p.parse_args()


def score_by_group(meta, ref_studies):
    """Score per diagnosis vs healthy in healthy-SD units; chronological age is a covariate in every model."""
    rows = []
    for g in sorted(set(meta.group) - {"healthy", "nan", "unknown"}):
        dg = meta[meta.group.eq(g)]
        if len(dg) < 3:
            continue
        studies = sorted(dg[STUDY].unique()); has_ctrl = [t for t in studies if t in ref_studies]
        d = meta[meta.group.isin(["healthy", g])].dropna(subset=["score", "age"]).copy()
        d["is_g"] = d.group.eq(g).astype(int)
        if d.is_g.sum() < 3:                     # e.g. every fold that scores this group had an empty signature
            continue
        row = dict(group=g, n=len(dg), studies=",".join(studies), studies_with_healthy=",".join(has_ctrl),
                   age_mean_group=float(dg.age.mean()), age_mean_healthy=float(d.age[d.is_g.eq(0)].mean()),
                   study_confounded=len(has_ctrl) == 0)
        row["pooled_delta_sd"], row["pooled_p"], _, _ = ols_effect("score ~ is_g + age", d)
        if has_ctrl:
            (row["study_adj_delta_sd"], row["study_adj_p"],
             row["study_adj_ci_lo"], row["study_adj_ci_hi"]) = ols_effect(f"score ~ is_g + age + C({STUDY})", d)
        rows.append(row)
    return pd.DataFrame(rows)


def pick_signature(res, fdr):
    """Genes at q < fdr, by direction of the age effect."""
    up = res[(res.padj < fdr) & (res.stat > 0)].index
    dn = res[(res.padj < fdr) & (res.stat < 0)].index
    return list(up), list(dn)


def run_cell_type(ct, a):
    d = os.path.join(a.cache, ct.replace(" ", "_"))
    z = np.load(os.path.join(d, "donor_sum_counts.npz"), allow_pickle=True)
    counts = pd.DataFrame(z["X"], index=z["index"].astype(str), columns=z["genes"].astype(str))
    meta = pd.read_csv(os.path.join(d, "donor_meta.csv"), index_col=0)
    meta.index = meta.index.astype(str)
    meta = meta.reindex(counts.index)
    for c in ("age", "n_cells"):
        meta[c] = pd.to_numeric(meta[c], errors="coerce")
    meta[STUDY] = meta[STUDY].astype(str)
    meta["group"] = meta[DISEASE].astype(str)
    meta["log10_nuclei"] = np.log10(meta.n_cells.clip(lower=1))

    # Every donor with a recorded age is kept, so that diseased donors can be scored.
    # The model itself is fitted on the healthy donors (discovery set) below.
    ok = meta.n_cells.ge(a.min_nuclei) & meta.age.notna() & meta.sex.notna()
    meta, counts = meta[ok], counts[ok.values]
    ns = meta[STUDY].value_counts()
    small = ns[ns < a.min_study_donors].index
    if len(small):
        meta = meta[~meta[STUDY].isin(small)]
        counts = counts.loc[meta.index]

    disc = meta[meta.group.eq("healthy")]
    if len(disc) < 8 or disc[STUDY].nunique() < 2:
        raise RuntimeError(f"only {len(disc)} discovery donors across {disc[STUDY].nunique()} studies")

    uni, n_uni_studies = gene_universe(counts, meta[STUDY].astype(str).reindex(counts.index),
                                       a.min_study_donors, a.detect_frac, a.min_mean_count)
    if len(uni) < 500:
        raise RuntimeError(f"gene universe too small ({len(uni)})")
    counts = counts[uni]
    # donors sampled in two zones: one profile per zone (step 11); the gene filter above uses one profile per donor
    meta, counts = add_zone_split(d, meta, counts, a.min_nuclei)

    design = f"~ {STUDY} + sex + age" if disc[STUDY].nunique() > 1 else "~ sex + age"
    res = run_deseq2(counts.loc[disc.index], disc[[STUDY, "sex", "age"]], design, "age",
                     label=f"{ct} age", n_cpus=a.n_cpus)
    res["lfc_per_unit"] = res.log2FoldChange * 10.0          # log2 fold change per decade

    up, dn = pick_signature(res, a.fdr)
    lcpm = logcpm(counts)
    Z, meta["z_reference"] = healthy_reference_z(lcpm, meta, a.min_healthy_per_study)
    refset = meta.group.eq("healthy") & meta.z_reference.eq("own-study healthy")
    ref_studies = set(meta.loc[meta.z_reference.eq("own-study healthy"), STUDY])
    meta["score_insample"] = in_sd(raw_score(Z, up, dn), meta, refset)
    # out-of-fold: every donor of a discovery study (healthy and disease) is scored with the LOSO
    # signature that never saw that study; studies outside discovery keep the full signature
    meta["score"], meta["score_signature"] = meta.score_insample, "full (study not in discovery)"
    loso = []
    for st_ in sorted(disc[STUDY].unique()):
        tr, te = disc[disc[STUDY].ne(st_)], disc[disc[STUDY].eq(st_)]
        idx = meta.index[meta[STUDY].eq(st_)]
        if tr[STUDY].nunique() < 2:
            meta.loc[idx, "score"], meta.loc[idx, "score_signature"] = np.nan, "no fold (one training study)"
            continue
        try:
            r2_ = run_deseq2(counts.loc[tr.index], tr[[STUDY, "sex", "age"]], design, "age",
                             label=f"{ct} LOSO -{st_}", n_cpus=a.n_cpus)
            u2, d2 = pick_signature(r2_, a.fdr)
            sc = in_sd(raw_score(Z, u2, d2), meta, refset)
            meta.loc[idx, "score"], meta.loc[idx, "score_signature"] = sc.loc[idx], f"LOSO -{st_}"
            rr, pp = spearmanr(te.age, sc.loc[te.index]) if len(te) >= 5 else (np.nan, np.nan)
            loso.append(dict(held_out=st_, n=len(te), rho=rr, p=pp, n_sig_up=len(u2), n_sig_down=len(d2),
                             overlap_up=len(set(u2) & set(up)) / max(len(up), 1),
                             overlap_down=len(set(d2) & set(dn)) / max(len(dn), 1)))
        except Exception as e:
            meta.loc[idx, "score"], meta.loc[idx, "score_signature"] = np.nan, "fold failed"
            loso.append(dict(held_out=st_, n=len(te), rho=np.nan, p=np.nan, error=str(e)[:120]))
    loso = pd.DataFrame(loso)
    disc = meta.loc[disc.index]
    dd_ = disc.dropna(subset=["score"])
    rho_in, p_in = spearmanr(disc.age, disc.score_insample)
    rho, p = spearmanr(dd_.age, dd_.score) if len(dd_) >= 5 else (np.nan, np.nan)
    slope, slope_p = ols_effect(f"score ~ age + C({STUDY})" if dd_[STUDY].nunique() > 1 else "score ~ age", dd_, "age")[:2]

    dis_tbl = score_by_group(meta, ref_studies)
    sa = dis_tbl.dropna(subset=["study_adj_p"]) if "study_adj_p" in dis_tbl else pd.DataFrame()
    return dict(res=res, up=up, dn=dn, meta=meta, loso=loso, dis=dis_tbl,
                summary=dict(cell_type=ct, n_donors=int(len(meta)),
                             n_discovery=int(len(disc)), n_studies=int(meta[STUDY].nunique()),
                             n_genes=int(len(uni)), universe_studies=int(n_uni_studies),
                             n_fdr=int((res.padj < a.fdr).sum()),
                             n_sig_up=int(len(up)), n_sig_down=int(len(dn)),
                             score_rho_insample=float(rho_in), score_rho_oof=float(rho), score_p_oof=float(p),
                             score_slope_sd_per_10_units=float(slope * 10) if np.isfinite(slope) else None,
                             score_slope_p=float(slope_p) if np.isfinite(slope_p) else None,
                             n_disease_tests=int(len(sa)),
                             min_disease_study_adj_p=float(sa.study_adj_p.min()) if len(sa) else None,
                             loso_mean_rho=float(loso.rho.mean()) if len(loso) else np.nan,
                             loso_n_folds=int(loso.rho.notna().sum()) if len(loso) else 0))


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)

    cts = a.cell_types or sorted(
        x for x in os.listdir(a.cache)
        if os.path.isdir(os.path.join(a.cache, x))
        and os.path.isfile(os.path.join(a.cache, x, "donor_sum_counts.npz")))
    cts = [c.replace("_", " ") for c in cts]

    summaries, sigs, dis_tabs, failed = [], [], [], {}
    for ct in cts:
        t = time.time()
        print(f"\n=== {ct}")
        try:
            r = run_cell_type(ct, a)
        except Exception as e:
            failed[ct] = str(e)[:200]
            print(f"  SKIPPED: {e}")
            traceback.print_exc(limit=1)
            continue

        o = os.path.join(a.out, ct.replace(" ", "_"))
        os.makedirs(o, exist_ok=True)
        r["res"].to_csv(os.path.join(o, "deseq2_age.csv"))
        pd.Series(r["up"]).to_csv(os.path.join(o, "signature_up.txt"), index=False, header=False)
        pd.Series(r["dn"]).to_csv(os.path.join(o, "signature_down.txt"), index=False, header=False)
        r["meta"].to_csv(os.path.join(o, "donors_scored.csv"))
        r["loso"].to_csv(os.path.join(o, "loso_transfer.csv"), index=False)
        if len(r["dis"]):
            r["dis"].to_csv(os.path.join(o, "score_disease.csv"), index=False)
        with open(os.path.join(o, "summary.json"), "w") as fh:
            json.dump(r["summary"], fh, indent=1)

        summaries.append(r["summary"])
        sg = r["res"].loc[[g for g in r["up"] + r["dn"] if g in r["res"].index],
                          ["lfc_per_unit", "stat", "pvalue", "padj"]].reset_index()
        sg["direction"] = np.where(sg.gene.isin(r["up"]), "up", "down")
        sigs.append(sg.assign(cell_type=ct))
        if len(r["dis"]):
            dis_tabs.append(r["dis"].assign(cell_type=ct))
        print(f"  done in {time.time()-t:.0f}s")

    if summaries:
        pd.DataFrame(summaries).sort_values("n_fdr", ascending=False).to_csv(
            os.path.join(a.out, "summary_all_celltypes.csv"), index=False)
        pd.concat(sigs, ignore_index=True).to_csv(
            os.path.join(a.out, "signature_all_celltypes.csv"), index=False)
    if dis_tabs:
        pd.concat(dis_tabs, ignore_index=True).to_csv(
            os.path.join(a.out, "score_disease_all_celltypes.csv"), index=False)

    cache_mf = os.path.join(a.cache, "manifest.json")
    filters = json.load(open(cache_mf)) if os.path.isfile(cache_mf) else {}
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(dict(settings=vars(a), n_ok=len(summaries), failed=failed,
                       pseudobulk_filters={k: filters.get(k) for k in
                                           ("source", "regions", "min_cells", "n_cells_kept", "input")}), fh, indent=1)
    print(f"\n-> {a.out}   {len(summaries)} cell types analysed, {len(failed)} skipped")
    if summaries:
        print(pd.DataFrame(summaries)[["cell_type", "n_donors", "n_discovery", "n_genes",
                                       "n_fdr", "score_rho_insample", "score_rho_oof", "loso_mean_rho",
                                       "min_disease_study_adj_p"]].round(3).to_string(index=False))

if __name__ == "__main__":
    main()
