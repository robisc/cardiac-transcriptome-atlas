#!/usr/bin/env python
"""
11_zone_split_pseudobulk.py — one pseudobulk per donor and diagnosis label, for donors sampled in more than one zone.

Step 10 sums every nucleus of a donor into one profile and gives it the diagnosis of the first nucleus. Three donors
of Kuppe et al. (P2, P3, P9) contributed both an infarcted and a remote-zone sample, so their profiles mix the two
zones under one label. This script rebuilds only those donors, split by diagnosis label, with the filters of step 10,
so that infarcted and remote tissue of the same donor enter the donor-level analyses as separate profiles.

The integrated h5ad is not loaded: obs columns are read one by one with h5py, and from the counts layer only the
rows of the affected nuclei are read (about 0.1 M of 2.3 M). Runs in minutes on a CPU node, a few GB of memory.

    python donor_level_analyses/11_zone_split_pseudobulk.py --input ./integrated_data/<integrated>.h5ad

Writes, next to the files of step 10 for each cell type:
    <cell_type>/zone_split_sum_counts.npz   profiles x genes, summed raw counts; index "<donor>|<diagnosis>"
    <cell_type>/zone_split_meta.csv         one row per profile, same columns as donor_meta.csv plus "donor"
and checks that the split profiles of each donor add up to its pooled profile in donor_sum_counts.npz.
"""

import argparse
import os

import h5py
import numpy as np
import pandas as pd

from donor_utils import DONOR, STUDY, DISEASE, CELLTYPE, REGION_COL, SRC_COL, L_COUNTS, CARRY, QC


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="the integrated h5ad that step 10 was run on")
    p.add_argument("--cache", default="./results/donor_pseudobulk", help="output folder of step 10")
    p.add_argument("--cell-types", nargs="*", default=None, help="default: every cell type of step 10")
    p.add_argument("--source", default="Nuclei")
    p.add_argument("--regions", nargs="*", default=["apex", "septum", "ventricle"])
    p.add_argument("--donors", nargs="*", default=None,
                   help="donors to split; default every donor with more than one diagnosis label after the filters")
    return p.parse_args()


def _str(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)


def read_col(h, col):
    """One obs column as a numpy array, categorical or plain, without reading the rest of obs."""
    g = h[f"obs/{col}"]
    if isinstance(g, h5py.Group) and "codes" in g:
        cats = _str(g["categories"][:]) if g["categories"].dtype.kind in "OSU" else g["categories"][:]
        codes = g["codes"][:]
        out = np.empty(len(codes), dtype=object)
        out[codes >= 0] = cats[codes[codes >= 0]]
        out[codes < 0] = np.nan
        return out
    v = g[:]
    return _str(v) if v.dtype.kind in "OS" else v


def sum_rows(h, rows, codes, n_prof, block=5000):
    """Sum rows of the counts layer (sorted indices) into n_prof profiles by codes, block by block, so the
    nuclei are never held densely in memory. Works for a CSR or a dense layer."""
    X = h[f"layers/{L_COUNTS}"]
    n_genes = h["var"][h["var"].attrs.get("_index", "_index")].shape[0]
    S = np.zeros((n_prof, n_genes))
    if isinstance(X, h5py.Dataset):                       # dense layer
        for s in range(0, len(rows), block):
            np.add.at(S, codes[s:s + block], X[rows[s:s + block]])
        return S
    if X.attrs.get("encoding-type", "csr_matrix") != "csr_matrix":
        raise SystemExit(f"layers/{L_COUNTS} is {X.attrs.get('encoding-type')}, expected csr_matrix")
    indptr = X["indptr"][:]
    # contiguous runs of rows are read in one slice each (nuclei of one sample are stored together)
    cuts = np.where(np.diff(rows) != 1)[0] + 1
    starts = np.concatenate([[0], cuts]); ends = np.concatenate([cuts, [len(rows)]])
    for s0, e0 in zip(starts, ends):
        for s in range(s0, e0, block):
            run = rows[s:min(s + block, e0)]
            a, b = indptr[run[0]], indptr[run[-1] + 1]
            data, idx = X["data"][a:b], X["indices"][a:b]
            local = np.repeat(np.arange(len(run)), np.diff(indptr[run[0]:run[-1] + 2]))
            np.add.at(S, (codes[s + local], idx), data)
    return S


def main():
    a = parse_args()
    cell_types = a.cell_types or sorted(x.replace("_", " ") for x in os.listdir(a.cache)
                                        if os.path.isfile(os.path.join(a.cache, x, "donor_sum_counts.npz")))
    with h5py.File(a.input, "r") as h:
        genes = _str(h["var"][h["var"].attrs.get("_index", "_index")][:]).astype(str)
        obs = pd.DataFrame({c: read_col(h, c) for c in [DONOR, STUDY, DISEASE, CELLTYPE, REGION_COL, SRC_COL]})
        keep = np.ones(len(obs), bool)
        if a.source and a.source.lower() != "any":
            keep &= obs[SRC_COL].astype(str).eq(a.source).to_numpy()
        if a.regions:
            keep &= obs[REGION_COL].astype(str).isin(a.regions).to_numpy()
        kept = obs[keep]
        n_lab = kept.groupby(DONOR)[DISEASE].nunique()
        donors = a.donors or sorted(n_lab[n_lab > 1].index)
        print(f"donors split by diagnosis: {donors}")
        extra = [c for c in CARRY + QC if f"obs/{c}" in h and c not in obs]

        for ct in cell_types:
            m = keep & obs[CELLTYPE].astype(str).eq(ct).to_numpy() & obs[DONOR].astype(str).isin(donors).to_numpy()
            rows = np.where(m)[0]
            if not len(rows):
                print(f"  {ct}: none of the donors has nuclei, skipped"); continue
            sub = obs.iloc[rows].copy()
            for c in extra:
                sub[c] = read_col(h, c)[rows]
            sub["profile"] = sub[DONOR].astype(str) + "|" + sub[DISEASE].astype(str)
            p_uniq, codes = np.unique(sub.profile.to_numpy(), return_inverse=True)
            S = np.rint(sum_rows(h, rows, codes, len(p_uniq))).astype(np.int64)

            carry = [c for c in CARRY if c in sub.columns]
            meta = sub.groupby("profile")[carry].first().reindex(p_uniq)
            for q in [c for c in QC if c in sub.columns]:
                meta[q] = pd.to_numeric(sub[q], errors="coerce").groupby(sub.profile).mean().reindex(p_uniq)
            meta[DISEASE] = [p.split("|", 1)[1] for p in p_uniq]
            meta["donor"] = [p.split("|", 1)[0] for p in p_uniq]
            meta["n_cells"] = np.bincount(codes).astype(int)
            meta.index.name = "profile"                       # "donor" is a column here: the person

            out = os.path.join(a.cache, ct.replace(" ", "_"))
            os.makedirs(out, exist_ok=True)
            np.savez_compressed(os.path.join(out, "zone_split_sum_counts.npz"), X=S, index=p_uniq.astype(str), genes=genes)
            meta.to_csv(os.path.join(out, "zone_split_meta.csv"))
            print(f"  {ct}: {len(p_uniq)} profiles\n" + meta[["donor", DISEASE, "n_cells"]].to_string())

            pooled = os.path.join(out, "donor_sum_counts.npz")      # the split profiles must add up to the pooled one
            if os.path.isfile(pooled):
                z = np.load(pooled, allow_pickle=True)
                P = pd.DataFrame(z["X"], index=z["index"].astype(str), columns=z["genes"].astype(str))
                for d in sorted(set(meta.donor)):
                    if d in P.index:
                        tot = S[meta.donor.eq(d).to_numpy()].sum(0)
                        diff = np.abs(P.loc[d, genes].to_numpy() - tot).max()
                        print(f"    check {d}: max |pooled - sum of split| = {diff}")


if __name__ == "__main__":
    main()
