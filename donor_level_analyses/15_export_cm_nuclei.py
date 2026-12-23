#!/usr/bin/env python
"""
15_export_cm_nuclei.py — metadata and UMAP coordinates of the ventricular cardiomyocyte nuclei.

Run from the repository root:

    python -u donor_level_analyses/15_export_cm_nuclei.py --input ./integrated_data/<cardiomyocyte sub-atlas>.h5ad

Applies the nucleus filters of step 14 (nuclei only, ventricular regions, >= 300 genes, >= 500 counts, <= 5 %
mitochondrial, doublet score <= 0.25 where present, scANVI probability >= 0.8) and exports one compact gzipped CSV of
nucleus metadata and the cardiomyocyte UMAP. No expression matrix is written.

Output (in --out)
    cm_nuclei.csv.gz       one row per nucleus: id, donor, study, disease state, sex, age, UMAP coordinates
    manifest.json          filters, timings
"""
import argparse, json, os, time
import numpy as np, pandas as pd

DONOR, STUDY = "donor", "study"
REGION, SOURCE = "anatomical_location_cons_lvl1", "source"
DISEASE = "disease_state_cons_lvl1"
VENTRICULAR = ["apex", "septum", "ventricle"]
KEEP_OBS = [DONOR, STUDY, DISEASE, "sex", "age"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="h5ad of the cardiomyocyte sub-atlas")
    p.add_argument("--out", default="./results/cm_nuclei")
    p.add_argument("--umap-key", default="X_umap_cm")
    p.add_argument("--min-genes", type=int, default=300)
    p.add_argument("--min-counts", type=int, default=500)
    p.add_argument("--max-pct-mt", type=float, default=5.0)
    p.add_argument("--max-doublet-score", type=float, default=0.25)
    p.add_argument("--min-scanvi-prob", type=float, default=0.8)
    return p.parse_args()


def main():
    a = parse_args()
    import scanpy as sc
    import scipy.sparse as sp
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    print(f"loading {a.input}", flush=True)
    ad = sc.read_h5ad(a.input)
    print(f"  {ad.shape} in {time.time()-t0:.0f}s; layers={list(ad.layers.keys())}; obsm={list(ad.obsm.keys())}", flush=True)

    obs = ad.obs
    n0 = ad.n_obs
    keep = np.ones(n0, dtype=bool)
    report = {}

    def step(name, mask):
        nonlocal keep
        keep &= np.asarray(mask)
        report[name] = int(keep.sum())
        print(f"  {name:<24} {int(keep.sum()):>8}", flush=True)

    if SOURCE in obs: step("source = Nuclei", obs[SOURCE].astype(str) == "Nuclei")
    if REGION in obs: step("ventricular region", obs[REGION].astype(str).isin(VENTRICULAR))
    X = ad.layers["counts"] if "counts" in ad.layers else ad.X
    if not sp.issparse(X): X = sp.csr_matrix(X)
    X = X.tocsr()
    n_counts = np.asarray(X.sum(axis=1)).ravel()
    n_genes = np.asarray(X.getnnz(axis=1)).ravel()
    mt = np.array([str(g).upper().startswith("MT-") for g in ad.var_names])
    pct_mt = np.asarray(X[:, mt].sum(axis=1)).ravel() / np.maximum(n_counts, 1) * 100
    step(f"genes >= {a.min_genes}", n_genes >= a.min_genes)
    step(f"counts >= {a.min_counts}", n_counts >= a.min_counts)
    step(f"pct_mt <= {a.max_pct_mt:g}", pct_mt <= a.max_pct_mt)
    if "doublet_score_provided" in obs:
        ds = pd.to_numeric(obs["doublet_score_provided"], errors="coerce").to_numpy()
        step(f"doublet <= {a.max_doublet_score:g}", ~(ds > a.max_doublet_score))
    if "cell_type_pred_scanvi_prob" in obs:
        pr = pd.to_numeric(obs["cell_type_pred_scanvi_prob"], errors="coerce").to_numpy()
        step(f"scanvi prob >= {a.min_scanvi_prob:g}", ~(pr < a.min_scanvi_prob))
    print(f"  keeping {int(keep.sum())} of {n0} nuclei", flush=True)

    ad = ad[keep].copy()
    del X

    out = pd.DataFrame(index=ad.obs_names.astype(str))
    for c in KEEP_OBS:
        if c in ad.obs: out[c] = ad.obs[c].astype(str).values if str(ad.obs[c].dtype) == "category" else ad.obs[c].values
    if a.umap_key in ad.obsm:
        um = np.asarray(ad.obsm[a.umap_key])[:, :2]
        out["umap_1"], out["umap_2"] = um[:, 0], um[:, 1]
    else:
        print(f"  WARNING: obsm['{a.umap_key}'] not found; UMAP columns omitted", flush=True)

    path = os.path.join(a.out, "cm_nuclei.csv.gz")
    out.to_csv(path, compression="gzip")
    man = dict(input=a.input, n_nuclei_in=int(n0), n_nuclei_kept=int(len(out)), filter_report=report,
               umap_key=a.umap_key, total_s=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(man, fh, indent=1, default=str)
    print(f"done -> {path} ({os.path.getsize(path)/1e6:.0f} MB, {len(out):,} nuclei, {time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
