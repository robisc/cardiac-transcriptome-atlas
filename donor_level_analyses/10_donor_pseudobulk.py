#!/usr/bin/env python
"""
10_donor_pseudobulk.py — donor-level pseudobulk for every consensus cell type.

Reads the integrated object once and sums the raw counts of all nuclei of a donor, per cell type.

    python donor_level_analyses/10_donor_pseudobulk.py --input ./integrated_data/<integrated>.h5ad

Filters
    --source Nuclei                  whole cells and nuclei are not comparable
    --regions apex septum ventricle  ventricular samples only
    --min-cells 10                   nuclei a donor needs in a cell type

Written per cell type (directory name = cell type with spaces as underscores)
    <cell_type>/donor_sum_counts.npz      donors x genes, summed raw counts
    <cell_type>/donor_meta.csv            one row per donor, carried from obs
    <cell_type>/n_cells.csv               nuclei per donor
    genes.csv                             shared gene order for every matrix
    manifest.json                         filters, cell types, shapes, timings
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from donor_utils import DONOR, CELLTYPE, REGION_COL, SRC_COL, L_COUNTS, CARRY, QC


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="integrated h5ad")
    p.add_argument("--out", default="./results/donor_pseudobulk")
    p.add_argument("--source", default="Nuclei", help="'Nuclei', 'Cells', or 'any'")
    p.add_argument("--regions", nargs="*", default=["apex", "septum", "ventricle"],
                   help="anatomical regions to keep; empty keeps all")
    p.add_argument("--min-cells", type=int, default=10,
                   help="drop donor x cell-type combinations below this (default 10)")
    p.add_argument("--cell-types", nargs="*", default=None, help="subset; default all present")
    return p.parse_args()


def indicator(codes, n):
    """Sparse n_groups x n_cells 0/1 matrix, so aggregation is one sparse matmul."""
    return sp.csr_matrix((np.ones(len(codes), np.float32),
                          (codes, np.arange(len(codes)))), shape=(n, len(codes)))


def aggregate(M, X):
    out = M @ X
    return np.asarray(out.todense()) if sp.issparse(out) else np.asarray(out)


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    import scanpy as sc

    t0 = time.time()
    print(f"reading {a.input}")
    adata = sc.read_h5ad(a.input)
    print(f"  {adata.n_obs:,} cells x {adata.n_vars:,} genes  [{time.time()-t0:.0f}s]")
    obs = adata.obs

    keep = np.ones(adata.n_obs, bool)
    if a.source and a.source.lower() != "any":
        keep &= obs[SRC_COL].astype(str).eq(a.source).to_numpy()
    if a.regions:
        keep &= obs[REGION_COL].astype(str).isin(a.regions).to_numpy()
    print(f"  filters keep {keep.sum():,} of {adata.n_obs:,} cells "
          f"(source={a.source}, regions={a.regions or 'all'})")

    genes = adata.var_names.to_numpy(dtype=str)
    pd.DataFrame(index=pd.Index(genes, name="gene")).to_csv(os.path.join(a.out, "genes.csv"))

    cts = a.cell_types or sorted(obs.loc[keep, CELLTYPE].astype(str).unique())
    manifest = dict(input=a.input, n_cells_total=int(adata.n_obs), n_cells_kept=int(keep.sum()),
                    source=a.source, regions=a.regions,
                    min_cells=a.min_cells, n_genes=int(adata.n_vars), cell_types={})

    for ct in cts:
        t = time.time()
        m = keep & obs[CELLTYPE].astype(str).eq(ct).to_numpy()
        if m.sum() == 0:
            print(f"  {ct}: no cells after filters, skipped"); continue
        sub = obs.loc[m]
        d = sub[DONOR].astype(str).to_numpy()
        d_uniq, d_codes = np.unique(d, return_inverse=True)
        n_d = np.bincount(d_codes, minlength=len(d_uniq))

        ok = n_d >= a.min_cells                      # donors too small to aggregate meaningfully
        if ok.sum() == 0:
            print(f"  {ct}: no donor reaches {a.min_cells} cells, skipped"); continue
        keep_d = set(d_uniq[ok])
        sel = np.isin(d, list(keep_d))
        idx = np.where(m)[0][sel]
        d2 = d[sel]
        d_uniq, d_codes = np.unique(d2, return_inverse=True)
        n_d = np.bincount(d_codes, minlength=len(d_uniq)).astype(np.float32)

        out = os.path.join(a.out, ct.replace(" ", "_"))
        os.makedirs(out, exist_ok=True)
        M = indicator(d_codes, len(d_uniq))

        Xc = adata.layers[L_COUNTS][idx]
        np.savez_compressed(os.path.join(out, "donor_sum_counts.npz"),
                            X=np.rint(aggregate(M, Xc)).astype(np.int64),
                            index=d_uniq.astype(str), genes=genes)
        del Xc

        sub2 = obs.iloc[idx]
        carry = [c for c in CARRY if c in sub2.columns]
        meta = sub2.groupby(DONOR, observed=True)[carry].first().reindex(d_uniq)
        for q in [c for c in QC if c in sub2.columns]:
            meta[q] = sub2.groupby(DONOR, observed=True)[q].mean().reindex(d_uniq)
        meta["n_cells"] = n_d.astype(int)
        meta.index.name = DONOR
        meta.to_csv(os.path.join(out, "donor_meta.csv"))
        pd.Series(n_d.astype(int), index=pd.Index(d_uniq, name=DONOR),
                  name="n_cells").to_csv(os.path.join(out, "n_cells.csv"))

        manifest["cell_types"][ct] = dict(n_cells=int(sel.sum()), n_donors=int(len(d_uniq)),
                                          seconds=round(time.time() - t, 1))
        print(f"  {ct:<28} {int(sel.sum()):>9,} cells  {len(d_uniq):>4} donors  [{time.time()-t:.0f}s]")

    manifest["total_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(a.out, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"\n-> {a.out}   {len(manifest['cell_types'])} cell types  [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
