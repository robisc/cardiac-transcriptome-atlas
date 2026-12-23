def recluster_cms_and_dotplot(
    cm_adata,
    latent_key="X_scANVI",        # latent rep to build neighbour graph on
    n_neighbors=30,
    n_pcs=None,                    # None → use full latent dim
    umap_min_dist=0.3,
    leiden_resolution=0.5,         # tune this to get more/fewer clusters
    n_top_genes=5,                 # DEGs per cluster for dotplot
    lognorm_layer="lognorm",       # layer for dotplot + DEG testing
    random_state=42,
    figsize_umap=(6, 5),
    figsize_dotplot=None,          # auto-calculated if None
    save_prefix=None,              # e.g. "cm_subclusters" → saves PDFs
):
    """
    Re-embed cardiomyocytes in their own latent space, run Leiden subclustering,
    and produce a UMAP + DEG dotplot for biological discovery.

    Parameters
    ----------
    cm_adata        : AnnData, CM-subset object (with X_scANVI in obsm)
    latent_key      : obsm key for the latent representation
    n_neighbors     : neighbours for the kNN graph
    leiden_resolution : higher → more clusters
    n_top_genes     : top N DEGs per cluster shown in dotplot
    lognorm_layer   : layer key for log-normalised counts (used for DEG + dotplot)
    save_prefix     : if set, saves UMAP and dotplot as PDFs with this prefix

    Returns
    -------
    cm_adata        : AnnData with 'X_umap_cm' and 'leiden_cm' added
    deg_df          : DataFrame of top DEGs per cluster
    """
    import pandas as pd

    # ── 0. Validate inputs ────────────────────────────────────────────────────
    assert latent_key in cm_adata.obsm, (
        f"'{latent_key}' not found in cm_adata.obsm. "
        f"Available keys: {list(cm_adata.obsm.keys())}"
    )
    assert lognorm_layer in cm_adata.layers, (
        f"'{lognorm_layer}' layer not found. "
        f"Available layers: {list(cm_adata.layers.keys())}"
    )

    print(f"[1/5] Building CM-specific neighbour graph on '{latent_key}'...")
    sc.pp.neighbors(
        cm_adata,
        use_rep=latent_key,
        n_neighbors=n_neighbors,
        n_pcs=n_pcs,
        random_state=random_state,
        key_added="cm_neighbors",   # stored separately, won't clobber global graph
    )

    print(f"[2/5] Running UMAP (min_dist={umap_min_dist})...")
    sc.tl.umap(
        cm_adata,
        neighbors_key="cm_neighbors",
        min_dist=umap_min_dist,
        random_state=random_state,
    )
    # Store under a CM-specific key so it doesn't overwrite the full dataset UMAP
    cm_adata.obsm["X_umap_cm"] = cm_adata.obsm["X_umap"].copy()

    print(f"[3/5] Running Leiden clustering (resolution={leiden_resolution})...")
    sc.tl.leiden(
        cm_adata,
        resolution=leiden_resolution,
        neighbors_key="cm_neighbors",
        key_added="leiden_cm",
        random_state=random_state,
    )
    n_clusters = cm_adata.obs["leiden_cm"].nunique()
    print(f"      → {n_clusters} subclusters found")

    print(f"[4/5] Running DEG testing (Wilcoxon, lognorm layer)...")
    # Point sc at the lognorm layer for testing
    cm_adata_tmp = cm_adata.copy()
    cm_adata_tmp.X = cm_adata_tmp.layers[lognorm_layer]

    sc.tl.rank_genes_groups(
        cm_adata_tmp,
        groupby="leiden_cm",
        method="wilcoxon",
        use_raw=False,
        pts=True,           # fraction expressed — useful for filtering noise
        n_genes=n_top_genes,
        key_added="rank_genes_cm",
    )
    # Copy result back
    cm_adata.uns["rank_genes_cm"] = cm_adata_tmp.uns["rank_genes_cm"]

    # Extract top N genes per cluster into a tidy DataFrame
    deg_result = cm_adata.uns["rank_genes_cm"]
    clusters = deg_result["names"].dtype.names
    records = []
    top_genes_ordered = []   # preserving cluster order for dotplot

    for cluster in clusters:
        genes = list(deg_result["names"][cluster][:n_top_genes])
        scores = list(deg_result["scores"][cluster][:n_top_genes])
        logfcs = list(deg_result["logfoldchanges"][cluster][:n_top_genes])
        pvals  = list(deg_result["pvals_adj"][cluster][:n_top_genes])
        for g, s, lfc, p in zip(genes, scores, logfcs, pvals):
            records.append({
                "cluster": cluster, "gene": g,
                "score": s, "logFC": lfc, "padj": p
            })
        top_genes_ordered.extend(genes)

    deg_df = pd.DataFrame(records)

    # Deduplicate while preserving order
    seen = set()
    unique_genes = []
    for g in top_genes_ordered:
        if g not in seen:
            unique_genes.append(g)
            seen.add(g)

    print(f"[5/5] Plotting UMAP and dotplot...")

    # ── UMAP ─────────────────────────────────────────────────────────────────
    fig_umap, ax = plt.subplots(figsize=figsize_umap)
    sc.pl.umap(
        cm_adata,
        color="leiden_cm",
        legend_loc="on data",
        legend_fontsize=7,
        title=f"CM subclusters (res={leiden_resolution})",
        frameon=False,
        ax=ax,
        show=False,
    )
    plt.tight_layout()
    if save_prefix:
        fig_umap.savefig(f"{save_prefix}_umap.pdf", bbox_inches="tight")
        print(f"      Saved: {save_prefix}_umap.pdf")
    plt.show()

    # ── Dotplot ───────────────────────────────────────────────────────────────
    n_genes_total = len(unique_genes)
    if figsize_dotplot is None:
        figsize_dotplot = (max(8, n_genes_total * 0.45), max(4, n_clusters * 0.55))

    dp = sc.pl.dotplot(
        cm_adata,
        var_names=unique_genes,
        groupby="leiden_cm",
        layer=lognorm_layer,
        use_raw=False,
        standard_scale="var",      # scale per gene → highlights relative expression
        figsize=figsize_dotplot,
        title=f"Top {n_top_genes} DEGs per CM subcluster",
        show=False,
        return_fig=True,
    )
    if save_prefix:
        dp.savefig(f"{save_prefix}_dotplot.pdf", bbox_inches="tight")
        print(f"      Saved: {save_prefix}_dotplot.pdf")
    dp.show()

    print("Done ✓")
    print(f"\nTop DEGs per cluster:\n")
    print(deg_df.groupby("cluster")[["gene","logFC","padj"]].apply(
        lambda x: x.to_string(index=False)
    ).to_string())

    return cm_adata, deg_df

def filter_cm_clusters_and_replot(
    cm_adata,
    deg_df,
    clusters_to_remove,              # e.g. ["3", "8", "10"]
    lognorm_layer="lognorm",
    leiden_key="leiden_cm",
    umap_key="X_umap_cm",
    n_top_genes=5,
    leiden_resolution=0.5,           # for title label only
    figsize_umap=(6, 5),
    figsize_dotplot=None,
    save_prefix=None,
):
    """
    Remove contamination/low-quality CM clusters, then replot UMAP + dotplot.

    Returns
    -------
    cm_adata_clean : filtered AnnData
    deg_df_clean   : filtered DEG DataFrame
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import scanpy as sc

    clusters_to_remove = [str(c) for c in clusters_to_remove]  # ensure str

    # ── 1. Filter AnnData ─────────────────────────────────────────────────────
    mask = ~cm_adata.obs[leiden_key].astype(str).isin(clusters_to_remove)
    cm_adata_clean = cm_adata[mask].copy()

    n_removed = mask.shape[0] - mask.sum()
    print(f"Removed {n_removed:,} cells from clusters {clusters_to_remove}")
    print(f"Remaining: {cm_adata_clean.n_obs:,} cells across "
          f"{cm_adata_clean.obs[leiden_key].nunique()} clusters")

    # ── 2. Filter DEG DataFrame ───────────────────────────────────────────────
    deg_df_clean = deg_df[~deg_df["cluster"].astype(str).isin(clusters_to_remove)].copy()

    # ── 3. Rebuild ordered unique gene list ───────────────────────────────────
    top_genes_ordered = (
        deg_df_clean
        .groupby("cluster", sort=False)
        .head(n_top_genes)["gene"]
        .tolist()
    )
    seen, unique_genes = set(), []
    for g in top_genes_ordered:
        if g not in seen:
            unique_genes.append(g)
            seen.add(g)

    n_clusters = cm_adata_clean.obs[leiden_key].nunique()

    # ── 4. UMAP ───────────────────────────────────────────────────────────────
    cm_adata_clean.obsm["X_umap"] = cm_adata_clean.obsm[umap_key].copy()

    fig_umap, ax = plt.subplots(figsize=figsize_umap)
    sc.pl.umap(
        cm_adata_clean,
        color=leiden_key,
        legend_loc="on data",
        legend_fontsize=7,
        title=f"CM subclusters — filtered (res={leiden_resolution})",
        frameon=False,
        ax=ax,
        show=False,
    )
    plt.tight_layout()
    if save_prefix:
        fig_umap.savefig(f"{save_prefix}_umap_filtered.pdf", bbox_inches="tight")
        print(f"Saved: {save_prefix}_umap_filtered.pdf")
    plt.show()

    # ── 5. Dotplot ────────────────────────────────────────────────────────────
    if figsize_dotplot is None:
        figsize_dotplot = (max(8, len(unique_genes) * 0.45), max(4, n_clusters * 0.55))

    dp = sc.pl.dotplot(
        cm_adata_clean,
        var_names=unique_genes,
        groupby=leiden_key,
        layer=lognorm_layer,
        use_raw=False,
        standard_scale="var",
        figsize=figsize_dotplot,
        title=f"Top {n_top_genes} DEGs per CM subcluster (filtered)",
        show=False,
        return_fig=True,
    )
    if save_prefix:
        dp.savefig(f"{save_prefix}_dotplot_filtered.pdf", bbox_inches="tight")
        print(f"Saved: {save_prefix}_dotplot_filtered.pdf")
    dp.show()

    print("\nCluster sizes after filtering:")
    print(cm_adata_clean.obs[leiden_key].value_counts().sort_index().to_string())

    return cm_adata_clean, deg_df_clean