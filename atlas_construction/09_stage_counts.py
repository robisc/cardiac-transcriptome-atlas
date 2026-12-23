#!/usr/bin/env python
"""
09_stage_counts.py — cell numbers at every stage of the atlas build.

Reads only obs columns of each h5ad with h5py (the matrices are never touched), so it runs in minutes
even on the ~800 GB objects. Run from the repository root:

    python -u atlas_construction/09_stage_counts.py

Writes results/stage_counts.json and prints a summary:
  per stage      n_obs, n_vars, cells per study (and per source where recorded)
  doublets       any doublet / Scrublet score column: cells scored, cells >= 0.3, flagged cells
  CM sub-atlas   cells, donors, Leiden clusters (leiden_cm, leiden_cm_named), source, region
"""

import json
import os

import h5py
import numpy as np
import pandas as pd

STAGES = [
    ("qc_merged", "QC/adata_QCed_merge_final_jn_nanrm_finalfinal_210524.h5ad"),
    ("scrublet", "QC/adata_QCed_scrublet_23052024.h5ad"),
    ("scrublet_200624", "QC/adata_QCed_scrublet_finalfinalfinal_200624.h5ad"),
    ("scrublet_240225", "QC/adata_QCed_scrublet_finalfinalfinal_240225_sparse.h5ad"),
    ("integrated", "integrated_data/20260324_adata_integrated_27990842_combinedCMs.h5ad"),
    ("cm_only", "integrated_data/20260414_adata_integrated_27990842_combinedCMs_only.h5ad"),
]
STUDY_COLS = ["study", "study_name", "dataset"]
OTHER_COLS = ["source", "anatomical_location_cons_lvl1", "donor", "cell_type_pred_source",
              "leiden_cm", "leiden_cm_named", "leiden"]


def _str(a):
    return np.array([x.decode() if isinstance(x, bytes) else x for x in a], dtype=object)


def read_col(h, col):
    g = h[f"obs/{col}"]
    if isinstance(g, h5py.Group) and "codes" in g:
        cats = g["categories"][:]
        cats = _str(cats) if cats.dtype.kind in "OS" else cats
        codes = g["codes"][:]
        out = np.empty(len(codes), dtype=object)
        out[codes >= 0] = cats[codes[codes >= 0]]
        return out
    v = g[:]
    return _str(v) if v.dtype.kind in "OS" else v


def stage(path):
    with h5py.File(path, "r") as h:
        ik = h["obs"].attrs.get("_index", "_index")
        vk = h["var"].attrs.get("_index", "_index")
        r = dict(path=path, n_obs=int(h["obs"][ik].shape[0]), n_vars=int(h["var"][vk].shape[0]))
        cols = list(h["obs"].keys())
        sc = next((c for c in STUDY_COLS if c in cols), None)
        if sc:
            r["per_study"] = pd.Series(read_col(h, sc)).astype(str).value_counts().to_dict()
        for c in OTHER_COLS:
            if c in cols:
                v = pd.Series(read_col(h, c)).astype(str)
                r[c] = int(v.nunique()) if c == "donor" else v.value_counts().to_dict()
        for c in cols:                       # doublet / Scrublet columns
            lc = c.lower()
            if "doublet" in lc or "scrub" in lc:
                v = read_col(h, c)
                try:
                    f = pd.to_numeric(pd.Series(v), errors="coerce")
                    if f.notna().any() and f.dropna().between(0, 1).all() and f.nunique() > 2:
                        r[f"doublet_col:{c}"] = dict(scored=int(f.notna().sum()), ge_0_3=int((f >= 0.3).sum()),
                                                     median=float(f.median()))
                    else:
                        r[f"doublet_col:{c}"] = pd.Series(v).astype(str).value_counts().head(10).to_dict()
                except Exception as e:
                    r[f"doublet_col:{c}"] = f"unreadable: {e}"
        r["obs_columns"] = cols
    return r


def main():
    out = {}
    for name, path in STAGES:
        if not os.path.isfile(path):
            print(f"{name}: missing ({path})"); continue
        try:
            out[name] = r = stage(path)
        except Exception as e:
            print(f"{name}: failed ({e})"); continue
        print(f"\n== {name}: {r['n_obs']:,} obs x {r['n_vars']:,} vars  ({path})")
        for k, v in r.items():
            if k in ("path", "n_obs", "n_vars", "obs_columns"):
                continue
            print(f"   {k}: {v if not isinstance(v, dict) or len(v) <= 25 else dict(list(v.items())[:25])}")
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/stage_counts.json", "w"), indent=1, default=str)
    print("\nwrote results/stage_counts.json")


if __name__ == "__main__":
    main()
