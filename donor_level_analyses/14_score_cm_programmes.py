#!/usr/bin/env python
"""
14_score_cm_programmes.py — score every ventricular cardiomyocyte nucleus on the predefined gene programmes.

CPU only; about 40 GB of memory, a few minutes plus scoring. Run from the repository root:

    python -u donor_level_analyses/14_score_cm_programmes.py --input ./integrated_data/<cardiomyocyte sub-atlas>.h5ad

Reads   the cardiomyocyte sub-atlas (with h5py, never loaded whole)
        results/cm_programmes/cm_programmes.json                 (step 13)
Writes  results/cm_programmes/
            cm_programme_scores.csv.gz   one row per nucleus: score_<p>, cnt_<p>, det_<p> for every programme
            manifest.json                filters, gene coverage, checks, timings

How it avoids loading the whole object, and which values it scores
------------------------------------------------------------------
X is a sparse CSR matrix and is read in full (about 14 GB). If X equals layers/counts on two row blocks it is taken
as the raw counts; otherwise the raw counts are read from the dense layers/counts in row blocks. The log-normalised
values are then computed here as log1p(counts / total counts * 10,000). The stored layers are not relied on: in the
cardiomyocyte object, layers/lognorm holds counts per 10,000 without the log transform, and X holds the
log-transformed values. The script reports how closely the stored X matches the recomputed values.

Nuclei are filtered exactly as in step 15 (nuclei only, ventricular regions, >= 300 genes, >= 500 counts,
<= 5 % mitochondrial, doublet score <= 0.25, scANVI probability >= 0.8), so the rows join 1:1 onto
results/cm_nuclei/cm_nuclei.csv.gz through new_index.

Scores
------
score_<p>  scanpy score_genes on log1p(counts per 10,000): mean of the programme genes minus the mean of
           expression-matched control genes (ctrl_size 50, 25 bins, seed 0)
cnt_<p>    raw counts falling on the programme genes
det_<p>    number of programme genes detected
"""
import argparse
import json
import os
import time

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp

VENTRICULAR = ["apex", "septum", "ventricle"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="h5ad of the cardiomyocyte sub-atlas")
    p.add_argument("--programmes", default="./results/cm_programmes/cm_programmes.json")
    p.add_argument("--out", default="./results/cm_programmes")
    p.add_argument("--min-genes", type=int, default=300)
    p.add_argument("--min-counts", type=int, default=500)
    p.add_argument("--max-pct-mt", type=float, default=5.0)
    p.add_argument("--max-doublet-score", type=float, default=0.25)
    p.add_argument("--min-scanvi-prob", type=float, default=0.8)
    p.add_argument("--ctrl-size", type=int, default=50)
    p.add_argument("--target-sum", type=float, default=1e4, help="counts per nucleus are scaled to this before log1p")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check-rows", type=int, default=2000)
    return p.parse_args()


def _str(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)


def read_col(h, col):
    g = h[f"obs/{col}"]
    if isinstance(g, h5py.Group):
        if "codes" in g:                                   # categorical
            cats = g["categories"][:]
            cats = _str(cats) if cats.dtype.kind in "OS" else cats
            codes = g["codes"][:]
            out = np.empty(len(codes), dtype=object); out[:] = np.nan
            out[codes >= 0] = cats[codes[codes >= 0]]
            return out
        if "values" in g:                                  # nullable array
            v = g["values"][:].astype(float)
            if "mask" in g: v[g["mask"][:].astype(bool)] = np.nan
            return v
        raise ValueError(f"unsupported obs encoding for {col}")
    v = g[:]
    return _str(v) if v.dtype.kind in "OS" else v


def read_csr(h, key, log):
    g = h[key]
    assert g.attrs.get("encoding-type") == "csr_matrix", f"{key} is not CSR"
    shape = tuple(int(s) for s in g.attrs["shape"])
    t = time.time()
    indptr = g["indptr"][:].astype(np.int64)
    indices = g["indices"][:]
    data = g["data"][:].astype(np.float32)
    log(f"  read {key}: shape {shape}, {len(data):,} non-zeros in {time.time() - t:.0f}s")
    X = sp.csr_matrix((data, indices, indptr), shape=shape)
    X.eliminate_zeros()                                    # stored zeros must not count as detected genes
    return X


def dense_rows(h, key, rows, block=20000, log=print):
    """Rows of a dense layer, read in contiguous blocks."""
    d = h[key]; out = np.empty((len(rows), d.shape[1]), dtype=np.float32); pos = 0
    for a in range(0, d.shape[0], block):
        sel = rows[(rows >= a) & (rows < a + block)]
        if len(sel):
            out[pos:pos + len(sel)] = d[a:a + block][sel - a]; pos += len(sel)
        if (a // block) % 5 == 0: log(f"    {key}: {min(a + block, d.shape[0]):,} rows read")
    return out


def main():
    a = parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    progs = json.load(open(a.programmes))["programmes"]
    man = dict(input=a.input, programmes=a.programmes, checks={})

    with h5py.File(a.input, "r") as h:
        names = _str(h["obs"][h["obs"].attrs["_index"]][:])
        genes = _str(h["var"][h["var"].attrs["_index"]][:])
        n0 = len(names)
        log(f"{a.input}: {n0:,} cells x {len(genes):,} genes")
        obs = {c: read_col(h, c) for c in ["source", "anatomical_location_cons_lvl1", "doublet_score_provided",
                                             "cell_type_pred_scanvi_prob"] if c in h["obs"]}
        X = read_csr(h, "X", log)

        # ── where are the raw counts? X if it equals layers/counts on two row blocks, else the dense layer ────
        k = min(a.check_rows, n0)
        blocks = [(0, k), (max(0, n0 // 2 - k // 2), max(0, n0 // 2 - k // 2) + k)]
        if "layers/counts" in h:
            x_is_counts = all(np.array_equal(X[s:e].toarray(), h["layers/counts"][s:e].astype(np.float32)) for s, e in blocks)
        else:
            x_is_counts = bool(np.allclose(X.data[:1000000], np.round(X.data[:1000000])))
            assert x_is_counts, "X is not integer-valued and there is no layers/counts"
        log(f"  X equals layers/counts on the check rows: {x_is_counts}")
        Xstored = None
        if not x_is_counts:
            log("  reading the raw counts from layers/counts (dense, in blocks)")
            Xstored = X
            d = h["layers/counts"]; parts = []
            for s in range(0, n0, 20000):
                parts.append(sp.csr_matrix(d[s:s + 20000].astype(np.float32)))
                if (s // 20000) % 5 == 0: log(f"    layers/counts: {min(s + 20000, n0):,} rows read")
            X = sp.vstack(parts).tocsr(); del parts
        man["checks"] = dict(x_is_counts=bool(x_is_counts))

        # ── nucleus filters, as in step 15 ─────────────────────────────────────────────────────────────────
        n_counts = np.asarray(X.sum(axis=1, dtype=np.float64)).ravel()
        n_genes = np.diff(X.indptr)
        mt = np.array([str(g).upper().startswith("MT-") for g in genes])
        pct_mt = np.asarray(X[:, mt].sum(axis=1, dtype=np.float64)).ravel() / np.maximum(n_counts, 1) * 100
        keep = np.ones(n0, dtype=bool); report = {}

        def step(name, mask):
            nonlocal keep
            keep &= np.asarray(mask); report[name] = int(keep.sum()); log(f"  {name:<24} {int(keep.sum()):>8,}")

        if "source" in obs: step("source = Nuclei", obs["source"].astype(str) == "Nuclei")
        if "anatomical_location_cons_lvl1" in obs: step("ventricular region", np.isin(obs["anatomical_location_cons_lvl1"].astype(str), VENTRICULAR))
        step(f"genes >= {a.min_genes}", n_genes >= a.min_genes)
        step(f"counts >= {a.min_counts}", n_counts >= a.min_counts)
        step(f"pct_mt <= {a.max_pct_mt:g}", pct_mt <= a.max_pct_mt)
        if "doublet_score_provided" in obs:
            ds = pd.to_numeric(pd.Series(obs["doublet_score_provided"]), errors="coerce").to_numpy()
            step(f"doublet <= {a.max_doublet_score:g}", ~(ds > a.max_doublet_score))
        if "cell_type_pred_scanvi_prob" in obs:
            pr = pd.to_numeric(pd.Series(obs["cell_type_pred_scanvi_prob"]), errors="coerce").to_numpy()
            step(f"scanvi prob >= {a.min_scanvi_prob:g}", ~(pr < a.min_scanvi_prob))
        rows = np.where(keep)[0]
        man.update(n_nuclei_in=int(n0), n_nuclei_kept=int(len(rows)), filter_report=report)

        C = X[rows].tocsr(); del X
        tot = n_counts[rows]

    # ── log-normalised values, computed here from the raw counts: log1p(counts / total counts * 10,000) ──────
    # (the stored layers are not relied on: in this object layers/lognorm holds counts per 10,000 WITHOUT the log)
    L = (sp.diags((a.target_sum / np.maximum(tot, 1)).astype(np.float64)) @ C.astype(np.float64)).tocsr()
    L.data = np.log1p(L.data).astype(np.float32); L = L.astype(np.float32)
    log(f"  log-normalised values computed from the raw counts (log1p of counts per {a.target_sum:g})")
    if Xstored is not None:                                 # report whether the stored X is this same quantity
        idx = rows[:: max(1, len(rows) // 5000)][:5000]
        diff = float(np.abs(Xstored[idx].toarray() - L[np.searchsorted(rows, idx)].toarray()).max())
        man["checks"]["stored_X_equals_log1p_cp10k_max_abs_diff"] = diff
        log(f"  stored X against the recomputed values on {len(idx):,} nuclei: max |difference| = {diff:.2e}")
        del Xstored

    # ── scores ──────────────────────────────────────────────────────────────────────────────────────────────
    import anndata as ad
    import scanpy as sc
    A = ad.AnnData(X=L, obs=pd.DataFrame(index=pd.Index(names[rows].astype(str), name="new_index")),
                   var=pd.DataFrame(index=pd.Index(genes.astype(str))))
    col = {g: i for i, g in enumerate(genes.astype(str))}
    Ccsc = C.tocsc()
    out = pd.DataFrame(index=A.obs_names)
    out["n_counts"], out["n_genes"], out["pct_mt"] = np.rint(tot).astype(np.int64), n_genes[rows].astype(np.int32), pct_mt[rows]
    cover = {}
    for name, v in progs.items():
        present = [g for g in v["genes"] if g in col]
        cover[name] = dict(kind=v["kind"], given=len(v["genes"]), found=len(present), missing=sorted(set(v["genes"]) - set(present)))
        t = time.time()
        if len(present) < 2:
            log(f"  {name}: only {len(present)} genes present, skipped"); continue
        sc.tl.score_genes(A, present, score_name="_s", ctrl_size=a.ctrl_size, random_state=a.seed)
        out[f"score_{name}"] = A.obs["_s"].to_numpy().astype(np.float32)
        sub = Ccsc[:, [col[g] for g in present]]
        out[f"cnt_{name}"] = np.rint(np.asarray(sub.sum(axis=1, dtype=np.float64)).ravel()).astype(np.int32)
        out[f"det_{name}"] = np.asarray((sub > 0).sum(axis=1)).ravel().astype(np.int16)
        log(f"  {name:38s} {len(present):4d}/{len(v['genes']):4d} genes, scored in {time.time() - t:.0f}s")

    path = os.path.join(a.out, "cm_programme_scores.csv.gz")
    out.round(5).to_csv(path, compression="gzip")
    man.update(coverage=cover, total_s=round(time.time() - t0, 1))
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
    log(f"done -> {path} ({os.path.getsize(path) / 1e6:.0f} MB, {len(out):,} nuclei, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
