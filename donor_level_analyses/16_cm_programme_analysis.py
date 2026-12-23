#!/usr/bin/env python
"""
16_cm_programme_analysis.py — cardiomyocyte gene programmes in disease, at the level of donors.

    python donor_level_analyses/16_cm_programme_analysis.py

Two views of the same predefined programmes (step 13):

 A  donor score     For every programme, a donor-level score computed as the ageing score of step 17: donor
                    pseudobulk of ventricular cardiomyocyte nuclei, log2 CPM, every gene z-scored against the
                    healthy donors of the donor's own study, mean z over the programme genes, expressed in
                    healthy-donor SD. Same donors and zone-split profiles as the ageing signature. Each diagnosis is
                    compared with healthy donors by score ~ disease + age + study (only studies with their own
                    healthy donors inform the estimate).
 B  nucleus share   From the per-nucleus scores (step 14): a nucleus is programme-high when its score lies above
                    the 90th percentile of the healthy nuclei of its own study. The donor-level share of
                    programme-high nuclei is then modelled like the donor score.

p values of the donor scores are adjusted with Benjamini-Hochberg across the programmes and the three diagnoses.

Reads   results/donor_pseudobulk/Cardiomyocyte/                 donor pseudobulk and zone-split profiles
        results/cm_programmes/cm_programmes.json                programmes (step 13)
        results/cm_programmes/cm_programme_scores.csv.gz        per-nucleus scores (step 14)
        results/cm_nuclei/cm_nuclei.csv.gz                      nucleus metadata (step 15)
Writes  results/cm_programme_analysis/
            donor_scores.csv, disease_effects.csv, nucleus_share_by_donor.csv, share_effects.csv, summary.json
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd

from donor_utils import (STUDY, DISEASE, MIN_NUCLEI, MIN_STUDY_DONORS, MIN_HEALTHY_PER_STUDY,
                         bh, gene_universe, add_zone_split, healthy_reference_z, in_sd, ols_effect)

warnings.filterwarnings("ignore")
CONTROLLED = ["NICM", "ICM_noninfarcted", "ICM_infarcted"]


def load_donors(cache):
    """Donor profiles of the ageing signature (step 17): same filters and gene universe."""
    z = np.load(os.path.join(cache, "donor_sum_counts.npz"), allow_pickle=True)
    counts = pd.DataFrame(z["X"], index=z["index"].astype(str), columns=z["genes"].astype(str))
    meta = pd.read_csv(os.path.join(cache, "donor_meta.csv"), index_col=0); meta.index = meta.index.astype(str)
    meta = meta.reindex(counts.index)
    for c in ("age", "n_cells"): meta[c] = pd.to_numeric(meta[c], errors="coerce")
    meta[STUDY] = meta[STUDY].astype(str); meta["group"] = meta[DISEASE].astype(str)
    meta["log10_nuclei"] = np.log10(meta.n_cells.clip(lower=1))
    ok = meta.n_cells.ge(MIN_NUCLEI) & meta.age.notna() & meta.sex.notna()
    meta, counts = meta[ok], counts[ok.values]
    ns = meta[STUDY].value_counts(); meta = meta[~meta[STUDY].isin(ns[ns < MIN_STUDY_DONORS].index)]; counts = counts.loc[meta.index]
    uni, _ = gene_universe(counts, meta[STUDY])
    return meta, counts, uni


def group_models(d, y, extra=""):
    """Each diagnosis against healthy donors: y ~ disease + age + study (+ extra), as for the ageing score."""
    rows = []
    for g in CONTROLLED:
        t = d[d.group.isin(["healthy", g])].dropna(subset=[y, "age"]).copy(); t["is_g"] = t.group.eq(g).astype(int)
        est, p, lo, hi = ols_effect(f"{y} ~ is_g + age + C({STUDY}){extra}", t)
        st = sorted(set(t.loc[t.is_g.eq(1), STUDY]) & set(d.attrs["ref_studies"]))
        tt = t[t[STUDY].isin(st)]
        rows.append(dict(contrast=g, delta=est, ci_lo=lo, ci_hi=hi, p=p, n_disease=int(tt.is_g.sum()),
                         n_healthy=int((tt.is_g == 0).sum()), studies=",".join(st)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="results/donor_pseudobulk/Cardiomyocyte", help="cardiomyocyte donor pseudobulk of steps 10 and 11")
    ap.add_argument("--programmes", default="results/cm_programmes/cm_programmes.json", help="gene programmes of step 13")
    ap.add_argument("--scores", default="results/cm_programmes/cm_programme_scores.csv.gz", help="per-nucleus scores of step 14")
    ap.add_argument("--cells", default="results/cm_nuclei/cm_nuclei.csv.gz", help="nucleus metadata of step 15")
    ap.add_argument("--out", default="results/cm_programme_analysis")
    ap.add_argument("--high-quantile", type=float, default=0.90)
    ap.add_argument("--min-share-nuclei", type=int, default=200)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    progs = json.load(open(a.programmes))["programmes"]

    # ── A  donor score from the pseudobulk ──────────────────────────────────────────────────────────────────
    meta, counts, uni = load_donors(a.cache)
    pg = sorted({g for v in progs.values() for g in v["genes"] if g in counts.columns})
    keep = list(dict.fromkeys(uni + pg))
    meta, counts = add_zone_split(a.cache, meta, counts[keep], MIN_NUCLEI)
    lib = counts[uni].sum(axis=1).to_numpy()[:, None]
    lcpm = pd.DataFrame(np.log2(counts.to_numpy() / lib * 1e6 + 1), index=counts.index, columns=counts.columns)
    Z, meta["z_reference"] = healthy_reference_z(lcpm, meta, MIN_HEALTHY_PER_STUDY)
    refset = meta.group.eq("healthy") & meta.z_reference.eq("own-study healthy")
    ref_studies = sorted(set(meta.loc[meta.z_reference.eq("own-study healthy"), STUDY]))
    detected = (counts > 0).mean()

    def score(genes):
        """Mean z of the programme genes in healthy SD, as the ageing score."""
        return in_sd(Z[genes].mean(axis=1), meta, refset)

    cover = {}
    for k, v in progs.items():
        g = [x for x in v["genes"] if x in counts.columns and detected[x] >= 0.5]
        cover[k] = dict(kind=v["kind"], given=len(v["genes"]), used=len(g), dropped=sorted(set(v["genes"]) - set(g)))
        meta[k] = score(g) if len(g) >= 2 else np.nan
    meta.attrs["ref_studies"] = ref_studies
    print(f"donor profiles: {len(meta)} ({meta.donor.nunique()} donors, {meta[STUDY].nunique()} studies); reference studies: {len(ref_studies)}")
    for k, c in cover.items():
        print(f"  {k:38s} {c['used']:4d}/{c['given']:4d} genes" + (f"   dropped (detected in < 50 % of donors): {', '.join(c['dropped'])}" if c["dropped"] else ""))

    eff = []
    for k in progs:
        for r in group_models(meta, k): eff.append(dict(programme=k, kind=progs[k]["kind"], model="age + study", **r))
    eff = pd.DataFrame(eff)
    eff["fdr"] = bh(eff.p)          # Benjamini-Hochberg across the programmes and the three diagnoses
    cols = [STUDY, "donor", "group", "sex", "age", "n_cells", "z_reference"] + list(progs)
    meta[[c for c in cols if c in meta]].to_csv(os.path.join(a.out, "donor_scores.csv"))
    eff.to_csv(os.path.join(a.out, "disease_effects.csv"), index=False)

    # ── B  share of programme-high nuclei per donor ─────────────────────────────────────────────────────────
    s = pd.read_csv(a.scores, index_col=0)
    c = pd.read_csv(a.cells, index_col=0, usecols=["new_index", "donor", STUDY, DISEASE, "sex", "age"]).loc[s.index]
    c["group"] = c[DISEASE].astype(str); c[STUDY] = c[STUDY].astype(str)
    c["profile"] = c.donor.astype(str) + "|" + c.group
    hl = c.group.eq("healthy").to_numpy()
    nh = c[hl].groupby(STUDY).donor.nunique(); ref2 = sorted(nh[nh >= MIN_HEALTHY_PER_STUDY].index)
    lit = [k for k, v in progs.items() if "gene_sources" in v]     # nucleus scores are analysed for the literature programmes
    high = pd.DataFrame(index=s.index)
    for k in lit:
        x = s[f"score_{k}"]
        thr = x[hl & c[STUDY].isin(ref2).to_numpy()].groupby(c[STUDY]).quantile(a.high_quantile)
        t = c[STUDY].map(thr).fillna(float(x[hl].quantile(a.high_quantile)))
        high[k] = (x > t).to_numpy()
    g = c.groupby("profile")
    share = (high.groupby(c.profile).mean() * 100)
    share[["donor", STUDY, "group", "sex"]] = g[["donor", STUDY, "group", "sex"]].first()
    share["age"] = pd.to_numeric(g.age.first(), errors="coerce"); share["n_nuclei"] = g.size()
    share = share[(share.n_nuclei >= a.min_share_nuclei) & share.age.notna()]
    share.attrs["ref_studies"] = ref2
    share.to_csv(os.path.join(a.out, "nucleus_share_by_donor.csv"))
    se = []
    for k in lit:
        for r in group_models(share, k): se.append(dict(programme=k, kind=progs[k]["kind"], **r))
    se = pd.DataFrame(se); se["fdr"] = np.nan
    for _, idx in se.groupby("contrast").groups.items(): se.loc[idx, "fdr"] = bh(se.loc[idx, "p"])
    se.to_csv(os.path.join(a.out, "share_effects.csv"), index=False)

    # agreement between the two donor-level views (mean nucleus score per profile against the pseudobulk score)
    mean_nuc = s[[f"score_{k}" for k in lit]].groupby(c.profile).mean()
    key = meta.donor.astype(str) + "|" + meta.group
    agree = {k: float(np.corrcoef(meta[k].to_numpy(), mean_nuc[f"score_{k}"].reindex(key).to_numpy())[0, 1])
             if mean_nuc[f"score_{k}"].reindex(key).notna().all() else float(pd.concat([meta[k].reset_index(drop=True), mean_nuc[f"score_{k}"].reindex(key).reset_index(drop=True)], axis=1).corr(method="spearman").iloc[0, 1])
             for k in lit}
    json.dump(dict(n_profiles=int(len(meta)), n_donors=int(meta.donor.nunique()), ref_studies=ref_studies, coverage=cover,
                   high_quantile=a.high_quantile, share_profiles=int(len(share)), share_ref_studies=ref2,
                   agreement_pseudobulk_vs_mean_nucleus_score=agree), open(os.path.join(a.out, "summary.json"), "w"), indent=1)

    pd.set_option("display.width", 250)
    show = eff.pivot(index="programme", columns="contrast", values="delta").reindex(list(progs))[CONTROLLED]
    print("\ndonor score, delta in healthy SD (age + study):"); print(show.round(2).to_string())
    f = eff.pivot(index="programme", columns="contrast", values="fdr").reindex(list(progs))[CONTROLLED]
    print("\nFDR:"); print(f.round(3).to_string())
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
