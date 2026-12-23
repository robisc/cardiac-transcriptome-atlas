import os
import torch
import scvi
import anndata
import sys
import scanpy as sc
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt

from scib_metrics.benchmark import Benchmarker
# from scvi.model.utils import mde

scvi.settings.seed = 43
print(f"Cuda support is {torch.cuda.is_available()}")

# We create the hyperparameter search
print("This is script version 1.4 - adding fix or samples")
params =  [(N_HIDDEN, N_LAYERS, N_LATENT, GENE_LIKELIHOOD, NORMALIZE, DROPOUT_RATE) for GENE_LIKELIHOOD in ["zinb"] for NORMALIZE in [False] for DROPOUT_RATE in [round(d,2) for d in np.arange(0.1,0.15,0.05)] for N_HIDDEN in [128,256] for N_LAYERS in range(2,5) for N_LATENT in range(30, 60, 10)]
print("#"*20)
print(os.system("free -m"))

print("#"*20)
print(f"The settings are:")
for s in sys.argv:
    print(f"    - {s}")

# We takeover the arguments of the shell script
adata_file = sys.argv[1]
task = int(sys.argv[2])
job_id = sys.argv[3]

print(f"This script integrates using {adata_file}")
N_HIDDEN = params[task][0]
N_LAYERS = params[task][1]
N_LATENT = params[task][2]
GENE_LIKELIHOOD = params[task][3]
NORMALIZE = params[task][4]
DROPOUT_RATE = params[task][5]
PLOTTING = False

print("The hyperparameters are:")
print(f"    - N_HIDDEN: {N_HIDDEN}")
print(f"    - N_LAYERS: {N_LAYERS}")
print(f"    - N_LATENT: {N_LATENT}")
print(f"    - GENE_LIKELIHOOD: {GENE_LIKELIHOOD}")
print(f"    - NORMALIZE: {NORMALIZE}")
print(f"    - DROPOUT_RATE: {DROPOUT_RATE}")

# Reading in respective file
print(f"Preparing the data")
print("-    Reading adata file")
adata = scvi.data.read_h5ad(f"{adata_file}")
print(os.system("free -m"))
print(os.system("nvidia-smi"))

if NORMALIZE:
    print(f"-    Normalizing data")
    sc.pp.normalize_total(adata)
    print(f"-    log1p data")
    sc.pp.log1p(adata)

print("_"*20)
print("scVI model")
print("    - fixing samples")
adata.obs["sample"] = adata.obs["sample"].astype(str)
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350187_HCAHeartST11121845") & (adata.obs["age"]=="72.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11350187"
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350187_HCAHeartST11121845") & (adata.obs["age"]=="47.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11121845"
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350184_HCAHeartST11121842") & (adata.obs["age"]=="72.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11350184"
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350184_HCAHeartST11121842") & (adata.obs["age"]=="47.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11121842"
adata.obs["age"] = adata.obs["age"].astype(float)
print(f"    - setting up model")
scvi.model.SCVI.setup_anndata(adata, layer = "counts", batch_key = "sample")
# Model is set up with input values from hyperparam search
scvi_model = scvi.model.SCVI(adata, n_hidden=N_HIDDEN, n_layers=N_LAYERS, n_latent=N_LATENT, gene_likelihood=GENE_LIKELIHOOD, dropout_rate=DROPOUT_RATE)
# Speeds up torch training and can be set to high/mid
torch.set_float32_matmul_precision('high')
print("    - starting Training")
scvi_model.train(max_epochs=200, early_stopping=True, early_stopping_patience=40, batch_size=4096, check_val_every_n_epoch=1)
scvi_model.save(f"./hp_search/{job_id}/scvi_model", overwrite=True)

if PLOTTING:
    # Extract latent representation to new layer and calculate umap
    print("    - getting latent space")
    adata.obsm["X_scVI"] = scvi_model.get_latent_representation()
    print("    - compute neighbors")
    sc.pp.neighbors(adata, use_rep="X_scVI", metric="correlation")
    print("    - calc umap")
    sc.tl.umap(adata, min_dist=0.4)
    print("    - plotting umap")
    sc.pl.umap(
        adata,
        color=["study", "sex", "anatomical_location", "disease_state", "cell_type_conc_lvl1"],
        frameon=False,
        ncols=1)
    plt.savefig(f"./hp_search/{job_id}/scvi_umap.png", dpi = 300, bbox_inches = "tight")

# Create scANVI model
print("_"*20)
print("scANVI model")
print("    - create new cell_type col with only HCA informaiton")
adata.obs["cell_type_ref"] = adata.obs["HCA_celltype"].astype(str)
adata.obs.loc[adata.obs["cell_type_ref"]=="nan", "cell_type_ref"] = "unknown"
adata.obs.loc[adata.obs["cell_type_ref"]=="Atrial Cardiomyocyte", "cell_type_ref"] = "Cardiomyocyte"
adata.obs.loc[adata.obs["cell_type_ref"]=="Ventricular Cardiomyocyte", "cell_type_ref"] = "Cardiomyocyte"
print("    - setting up model")
scanvi_model = scvi.model.SCANVI.from_scvi_model(
    scvi_model,
    adata=adata,
    labels_key="cell_type_ref",
    unlabeled_category="unknown")
print("    - start scANVI training")
# if N_HIDDEN >= 256 or N_LATENT >=40 or N_LAYERS >=4:
#     grad_clip_scanvi = 2
#     lr = 0.001
# else:
#     grad_clip_scanvi = 4.0
#     lr = 0.001

grad_clip_scanvi = 2.0
lr = 0.001

print(f"    - gradient clip = {grad_clip_scanvi}")
# print(f"    - learning rate = {lr}")
scanvi_model.train(max_epochs=100, early_stopping=True, early_stopping_patience=40, gradient_clip_val=grad_clip_scanvi, batch_size=4096, check_val_every_n_epoch=1, plan_kwargs={"reduce_lr_on_plateau": True})
print("    - save model")
scanvi_model.save(f"./hp_search/{job_id}/scanvi_model", overwrite=True)

fig, axs = plt.subplots(nrows = 3, ncols = 1, figsize = (10,10))
scvi_model.history["reconstruction_loss_validation"].plot(ax = axs[0])
scanvi_model.history["reconstruction_loss_validation"].plot(ax = axs[0])
scvi_model.history["elbo_validation"].plot(ax = axs[1])
scanvi_model.history["elbo_validation"].plot(ax = axs[1])
scvi_model.history["validation_loss"].plot(ax = axs[2])
scanvi_model.history["validation_loss"].plot(ax = axs[2])
plt.savefig(f"./hp_search/{job_id}/training_plot.png", dpi = 150, bbox_inches = "tight")

if PLOTTING:
    print("    - extract latent space")
    adata.obsm["X_scANVI"] = scanvi_model.get_latent_representation(adata)  
    # adata.obsm["X_mde_scanvi"] = mde(adata.obsm["X_scANVI"])
    print("    - compute neighbors")
    sc.pp.neighbors(adata, use_rep="X_scANVI", metric="correlation")
    print("    - calc umap")
    sc.tl.umap(adata, min_dist=0.4)
    print("    - plotting umap")
    sc.pl.umap(
        adata,
        color=["study", "sex", "anatomical_location", "disease_state", "cell_type_conc_lvl1"],
        frameon=False,
        ncols=1)
    plt.savefig(f"./hp_search/{job_id}/scANVI_umap.png", dpi = 300, bbox_inches = "tight")

print("Script finished")
