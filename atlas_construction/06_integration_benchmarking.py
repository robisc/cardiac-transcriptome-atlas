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

scvi.settings.seed = 42

# We create the hyperparameter search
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

# Finding the correct filepath
parameters = ["N_HIDDEN", "N_LAYERS", "N_LATENT", "GENE_LIKELIHOOD", "NORMALIZE", "DROPOUT_RATE"]
base_path = "./hp_search"
run_paths = os.listdir(base_path)
run_paths = [p for p in run_paths if p!="benchmarking"]
target_path = None
for run_path in run_paths:
    files = os.listdir(base_path+"/"+run_path)
    # files = [f.split(".")[0] for f in files]
    print(files)
    if any([f.endswith(f"_{task}.out") for f in files]):
        print("Files found")
        target_path = run_path
        logfile = files[np.where([f.endswith(f"_{task}.out") for f in files])[0][0]]
        lines = open(f"{base_path}/{target_path}/{logfile}").readlines()
        results_loop = {}
        for line in lines:
            for parameter in parameters:
                if parameter in line:
                    results_loop[parameter] = line.split(' ')[-1].replace("\n","")
        pd.DataFrame(results_loop.values(), results_loop.keys()).T.to_csv(f"{base_path}/{run_path}/parameters.csv")
        break
if target_path == None:
    sys.exit("Target path was not found, maybe the model is not trained yet")


# Reading in respective file
print(f"Preparing the data")
print("-    Reading adata file")
adata = scvi.data.read_h5ad(f"{adata_file}")
print(adata.layers)
print("-    Creating cell_type_ref column")
adata.obs["cell_type_ref"] = adata.obs["HCA_celltype"].astype(str)
adata.obs.loc[adata.obs["cell_type_ref"]=="nan", "cell_type_ref"] = "unknown"
adata.obs.loc[adata.obs["cell_type_ref"]=="Atrial Cardiomyocyte", "cell_type_ref"] = "Cardiomyocyte"
adata.obs.loc[adata.obs["cell_type_ref"]=="Ventricular Cardiomyocyte", "cell_type_ref"] = "Cardiomyocyte"
print("    - fixing samples")
adata.obs["sample"] = adata.obs["sample"].astype(str)
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350187_HCAHeartST11121845") & (adata.obs["age"]=="72.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11350187"
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350187_HCAHeartST11121845") & (adata.obs["age"]=="47.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11121845"
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350184_HCAHeartST11121842") & (adata.obs["age"]=="72.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11350184"
adata.obs.loc[(adata.obs["sample"]=="HeartCellAtlasNature2023_HCAHeartST11350184_HCAHeartST11121842") & (adata.obs["age"]=="47.5"), "sample"] = "HeartCellAtlasNature2023_HCAHeartST11121842"
adata.obs["age"] = adata.obs["age"].astype(float)

print("-    Determine which studies are fully annotated")
def not_specified(x):
    return (x == "Not specified").mean()
gb = adata.obs.groupby("study", observed=True).agg({"cell_type_conc_lvl1": not_specified}).sort_values(by="cell_type_conc_lvl1").reset_index()
gb.columns = ["study", "cell_type_conc_lvl1_unspecified"]
annotated_studies = gb.loc[gb["cell_type_conc_lvl1_unspecified"] == 0, "study"].values

print(os.system("free -m"))
print(os.system("nvidia-smi"))

# print("_"*20)
# print("scVI model")
# print(f"    - loading model from {base_path}/{run_path}/scvi_model")
# model_scvi = scvi.model.SCVI.load(f"{base_path}/{run_path}/scvi_model", adata)
# print(f"    - creating X_scVI layer")
# adata.obsm["X_scVI"] = model_scvi.get_latent_representation()
# Create scANVI model
print("_"*20)
print("scANVI model")
print(f"    - loading model from {base_path}/{run_path}/scanvi_model")
model_scanvi = scvi.model.SCANVI.load(f"{base_path}/{run_path}/scanvi_model", adata)
print(f"    - creating X_scANVI layer")
adata.obsm["X_scANVI"] = model_scanvi.get_latent_representation(adata) 
# Start benchmarking
from scib_metrics.benchmark import Benchmarker

print("_"*20)
print("Benchmarking")
# print("    - create PCA as reference")
# sc.tl.pca(adata)
print("    - start benchmarking")
bm = Benchmarker(
    adata[adata.obs["study"].isin(annotated_studies)],
    batch_key="sample",
    label_key="cell_type_conc_lvl1",
    embedding_obsm_keys=["X_scANVI"], #"X_pca", 
    # pre_integrated_embedding_obsm_key="X_pca",
    n_jobs=-1,
)
bm.benchmark()
bm.plot_results_table(min_max_scale=False)
plt.savefig(f"{base_path}/{run_path}/benchmarker.png", dpi = 300, bbox_inches = "tight")
df = bm.get_results(min_max_scale=False)
df.to_csv(f"{base_path}/{run_path}/benchmarker_{N_HIDDEN}_{N_LAYERS}_{N_LATENT}_{GENE_LIKELIHOOD}_{NORMALIZE}.csv")
print(os.system("free -m"))
print("Script finished")
