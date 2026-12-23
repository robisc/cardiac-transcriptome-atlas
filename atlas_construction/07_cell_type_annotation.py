PERCENTILE = 15

# --- Step 1: scANVI predictions + per-cell probabilities ---
scanvi_probs = model_scanvi.predict(soft=True)       # DataFrame: cells × cell type labels
scanvi_labels = scanvi_probs.idxmax(axis=1)          # top predicted label
scanvi_max_prob = scanvi_probs.max(axis=1)           # confidence of that label

adata.obs["cell_type_pred_scanvi"] = scanvi_labels.values
adata.obs["cell_type_pred_scanvi_prob"] = scanvi_max_prob.values

# --- Step 2: CellTypist predictions mapped to coarse labels ---
# majority_voting=True means the relevant column is "majority_voting"
celltypist_fine = predictions.predicted_labels["majority_voting"]
celltypist_coarse = celltypist_fine.map(cell_type_map)

# Flag anything not in cell_type_map as "Unassigned"
celltypist_coarse = celltypist_coarse.fillna("Unassigned")

adata.obs["cell_type_pred_celltypist_fine"] = celltypist_fine.values
adata.obs["cell_type_pred_celltypist"] = celltypist_coarse.values

# --- Step 3: Consensus: scANVI if confident, else CellTypist ---
threshold = np.percentile(adata.obs["cell_type_pred_scanvi_prob"], PERCENTILE)
use_scanvi = adata.obs["cell_type_pred_scanvi_prob"] > threshold

adata.obs["cell_type_pred_ensemble"] = np.where(
    use_scanvi,
    adata.obs["cell_type_pred_scanvi"],
    adata.obs["cell_type_pred_celltypist"]
)
adata.obs["cell_type_pred_source"] = np.where(use_scanvi, "scANVI", "CellTypist")

# --- Step 4: Summary ---
print(f"Cells using scANVI:     {use_scanvi.sum():>6} ({100*use_scanvi.mean():.1f}%)")
print(f"Cells using CellTypist: {(~use_scanvi).sum():>6} ({100*(~use_scanvi).mean():.1f}%)")
print()
print("CellTypist fallback — breakdown by scANVI label:")
print(
    adata.obs.loc[~use_scanvi]
    .groupby(["cell_type_pred_scanvi", "cell_type_pred_celltypist"])
    .size()
    .rename("n_cells")
    .reset_index()
    .sort_values("n_cells", ascending=False)
    .to_string(index=False)
)

# --- Step 5: Visualise confidence distribution and source on UMAP ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

sc.pl.umap(adata, color="cell_type_pred_ensemble", ax=axes[0],
           show=False, frameon=False, title="Consensus cell type")

sc.pl.umap(adata, color="cell_type_pred_source", ax=axes[1],
           show=False, frameon=False, title="Annotation source",
           palette={"scANVI": "steelblue", "CellTypist": "tomato"})

sc.pl.umap(adata, color="cell_type_pred_scanvi_prob", ax=axes[2],
           show=False, frameon=False, title="scANVI confidence",
           color_map="RdYlGn", vmin=0, vmax=1)

plt.tight_layout()
plt.show()