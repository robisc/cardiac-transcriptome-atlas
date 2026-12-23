# CARTA: an integrated cardiac transcriptome atlas of the human heart

Code for the manuscript

> Schmitt RJEA\*, Oexner RR\*, Takemura-James CK, Zoccarato A, Theofilatos K, Shah AM.
> **An integrated cardiac transcriptome atlas defines core disease and ageing signatures of the human heart.**
> bioRxiv 2026.12.21.775682 (2026). <https://www.biorxiv.org/content/10.64898/2026.12.21.775682>
> (\* equal contribution)

CARTA (CARdiac Transcriptome Atlas) integrates 18 published single-cell and single-nucleus RNA-sequencing studies of the human heart:
2,310,777 cells and nuclei from 182 donors in 11 consensus cell types. This repository holds the code that
converts and harmonises the studies, performs quality control, integration, benchmarking and cell-type annotation,
runs the donor-level analyses (differential expression in disease, cardiomyocyte gene programmes, ageing
signature) and builds the figures and supplementary tables.

## Repository layout

The numeric prefix of a file is its place in the order of execution. All commands are run from the root of the
repository; paths inside the scripts are relative to it.

### `atlas_construction/`

| Step | File | What it does |
|---|---|---|
| 01 | `01_convert_and_harmonise_genes.py` (`.sh`) | Converts one study (count matrix, genes, barcodes, metadata) to AnnData and brings its genes to Ensembl release 110: the release of the study's gene identifiers is detected, gene symbols are mapped to Ensembl identifiers, identifiers are followed release by release to release 110, and the genes are filtered against the HGNC table. |
| 02 | `02_quality_control.ipynb` | Uniform quality control: total counts of at least 200; mitochondrial and ribosomal fractions below 20% for whole cells and 5% for nuclei; samples with fewer than 30 cells dropped. |
| 03 | `03_scrublet.ipynb` | Scrublet doublet scores per study, with sample as batch key. |
| 04 | `04_merge_scrublet.ipynb` | Joins the doublet scores and keeps cells and nuclei with a score below 0.3. |
| 05 | `05_integration_hyperparameter_search.py` (`.sh`) | Trains scVI and then scANVI for one configuration of the hyperparameter grid (18 configurations: 128 or 256 hidden units, 2 to 4 layers, 30, 40 or 50 latent dimensions; ZINB likelihood). Run as a SLURM array, one task per configuration. |
| 06 | `06_integration_benchmarking.py` (`.sh`) | Benchmarks the scANVI latent space of one configuration with scib-metrics, on the studies with complete author cell-type labels. |
| 07 | `07_cell_type_annotation.py` | Ensemble cell-type assignment: the scANVI label, replaced by the CellTypist label for the 15% of cells and nuclei with the lowest scANVI probability. |
| 08 | `08_cardiomyocyte_subatlas.py` | Cardiomyocyte sub-atlas: neighbour graph on the scANVI latent space (k = 30), UMAP (min_dist = 0.3), Leiden clustering (resolution 0.5), marker genes per cluster and removal of clusters. |
| 09 | `09_stage_counts.py` | Cells and nuclei per study at each stage of the atlas build. |

### `donor_level_analyses/`

| Step | File | What it does |
|---|---|---|
| 10 | `10_donor_pseudobulk.py` | Sums the raw counts of all nuclei of a donor, per consensus cell type (nuclei from ventricular samples; at least 10 nuclei per donor and cell type). |
| 11 | `11_zone_split_pseudobulk.py` (`.sh`) | For donors sampled in an infarcted and a non-infarcted zone: one pseudobulk profile per zone. |
| 12 | `12_disease_differential_expression.py` | PyDESeq2, one model per cell type with study, sex and diagnosis (`~ study + sex + diagnosis`), one Wald test per diagnosis; core disease signature per cell type. |
| 13 | `13_build_cm_programmes.py` | The 12 cardiomyocyte gene programmes (two from the cardiac literature with a source for every gene, ten MSigDB Hallmark gene sets as provided by the decoupler package). |
| 14 | `14_score_cm_programmes.py` | Scores every ventricular cardiomyocyte nucleus on the programmes. |
| 15 | `15_export_cm_nuclei.py` | Metadata and UMAP coordinates of the same nuclei. |
| 16 | `16_cm_programme_analysis.py` | Donor-level programme scores and the share of programme-high nuclei per donor; each diagnosis against healthy donors, adjusted for age and study. |
| 17 | `17_ageing_signature.py` | Age model on healthy donors (`~ study + sex + age`), ageing signature, donor-level ageing score with leave-one-study-out scoring, and the score of each diagnosis against healthy donors. |
| | `donor_utils.py` | Functions and settings shared by steps 10 to 17. |

### `figures_and_tables/`

| Step | File | Writes |
|---|---|---|
| 18 | `18_figure2_atlas.py` | Figure 2 |
| 19 | `19_figure3_disease_de.py` | Figure 3; `tables/disease_de_counts.csv`, `tables/disease_core_signature.csv` |
| 20 | `20_figure4_ageing.py` | Figure 4; `tables/age_signature_genes.csv`, `tables/age_score_disease_models.csv`, `tables/age_score_infarct_vs_remote.csv` |
| 21 | `21_supp_figure1_donor_metadata.py` | Supplementary Figure 1; `tables/donor_metadata_availability.csv` |
| 22 | `22_supp_figure2_cm_programmes.py` | Supplementary Figure 2; `tables/cm_programme_effects.csv` |
| 23 | `23_supplementary_tables.py` | Supplementary Tables 1 to 7 as one workbook (`tables/Supplementary_Tables.xlsx`) |
| | `plotting.py`, `panels_umap.py`, `panels_benchmark.py` | Shared style and panels |

## Environments

| File | Used for | Main versions |
|---|---|---|
| `environments/preprocessing.yml` | steps 01 to 04 | Python 3.9, scanpy 1.10.0, anndata 0.10.4, scvi-tools 1.0.4, scrublet 0.2.3, pyensembl 2.2.9 |
| `environments/integration.txt` | steps 05 to 11, 14, 15 | Python 3.12, scvi-tools 1.3.0, scib-metrics 0.5.4, scanpy 1.11.1, anndata 0.11.4, celltypist 1.7.1 |
| `environments/analysis.yml` | steps 12, 13, 16 to 23 | Python 3.14, PyDESeq2 0.5.4, statsmodels 0.14.6, SciPy 1.17.1, pandas 2.3.3, NumPy 2.4.4, matplotlib 3.10.9 |

```sh
conda env create -f environments/preprocessing.yml
conda env create -f environments/analysis.yml
pip install -r environments/integration.txt        # into a Python 3.12 environment
```

Steps 01 to 11, 14 and 15 work on the full count matrices and were run on a high-performance computing cluster
(SLURM; a GPU node for steps 05 and 06, up to 512 GB of memory for the conversion). Steps 12, 13 and 16 to 23 run on a
workstation in minutes.

## Inputs

| Input | Where it goes | Used by |
|---|---|---|
| Count matrix, genes, barcodes and metadata of each study (the studies are listed in Supplementary Table 1 of the manuscript) | `final_data/<study>/seurat_files/` as `matrix.mtx`, `genes.tsv`, `barcodes.tsv`, `metadata_reformatted.csv` | 01 |
| Ensembl gene annotations of releases 80 to 110 | installed with pyensembl (`pyensembl install --release <n> --species homo_sapiens`) | 01 |
| Ensembl stable-identifier history of release 110: tables `mapping_session`, `mapping_set` and `stable_id_event` of the core database `homo_sapiens_core_110_38` | `ensembl_releases/ensemblrelease_110/` as tab-separated `.txt` files | 01 |
| HGNC gene table (custom download from genenames.org with the columns HGNC ID, Status, Approved symbol, Approved name, Locus group, Locus type, Ensembl gene ID) | `hugos.txt` | 01 |
| Harmonised metadata of all studies | `metadata_merged/` | 02 |
| CellTypist model `Healthy_Adult_Heart` | downloaded by CellTypist | 07 |
| MSigDB Hallmark gene sets as provided by the decoupler package (`decoupler.op.hallmark(organism="human")`, decoupler 2.2.0), as a table with the columns `source` (name of the set without the prefix `HALLMARK_`) and `target` (gene symbol) | `resources/msigdb_hallmark_net.csv` | 13 |
| Cell-level metadata of the integrated atlas (the `obs` table with the UMAP coordinates as columns `umap_0` and `umap_1`) | `data/adata_obs_ensemble.parquet` | 18, 21, 23 |
| Benchmark summary: one row per configuration, collected from the `benchmarker_*.csv` files of step 06 (columns `job`, `hidden`, `layers`, `latent`, `bio`, `batch`, `total`) | `results/integration_benchmark/summary_all_runs.csv` | 18, 23 |
| Cells and nuclei per study after conversion, quality control and doublet removal (columns `study`, `atlas_study_id`, `converted`, `qc`, `scrublet`, `qc_kept`, `doublet_removed`; from step 09 and the converted objects) | `tables/qc_per_study.csv` | 23 |

## Running the steps

### Atlas construction

```sh
# 01  one job per study
sbatch atlas_construction/01_convert_and_harmonise_genes.sh <study>

# 02-04  notebooks, run in order

# 05  one array task per configuration of the grid; logs and models go to hp_search/<job>/
sbatch --array=0-17 atlas_construction/05_integration_hyperparameter_search.sh <adata.h5ad>

# 06  same array range; finds the run of each configuration through its log in hp_search/<job>/
sbatch --array=0-17 atlas_construction/06_integration_benchmarking.sh <adata.h5ad>

# 09
python -u atlas_construction/09_stage_counts.py
```

The selected model has 256 hidden units, 2 layers and 40 latent dimensions (array task 10).

### Donor-level analyses

```sh
python donor_level_analyses/10_donor_pseudobulk.py --input integrated_data/<integrated atlas>.h5ad
sbatch donor_level_analyses/11_zone_split_pseudobulk.sh integrated_data/<integrated atlas>.h5ad
python donor_level_analyses/12_disease_differential_expression.py
python donor_level_analyses/13_build_cm_programmes.py
python -u donor_level_analyses/14_score_cm_programmes.py --input integrated_data/<cardiomyocyte sub-atlas>.h5ad
python -u donor_level_analyses/15_export_cm_nuclei.py --input integrated_data/<cardiomyocyte sub-atlas>.h5ad
python donor_level_analyses/16_cm_programme_analysis.py
python donor_level_analyses/17_ageing_signature.py
```

The defaults are the settings of the manuscript. Step 12 needs the profiles of steps 10 and 11; step 16 needs steps
10, 11, 13, 14 and 15; step 17 needs steps 10 and 11. Outputs go to `results/`:

| Folder | Written by |
|---|---|
| `results/donor_pseudobulk/` | 10, 11 |
| `results/disease_de/` | 12 |
| `results/cm_programmes/` | 13, 14 |
| `results/cm_nuclei/` | 15 |
| `results/cm_programme_analysis/` | 16 |
| `results/ageing_signature/` | 17 |

### Figures and supplementary tables

```sh
python figures_and_tables/18_figure2_atlas.py
python figures_and_tables/19_figure3_disease_de.py
python figures_and_tables/20_figure4_ageing.py
python figures_and_tables/21_supp_figure1_donor_metadata.py
python figures_and_tables/22_supp_figure2_cm_programmes.py
python figures_and_tables/23_supplementary_tables.py
```

Figures are written to `figures/` as PNG, PDF and SVG, tables to `tables/`. Step 23 reads the tables written by steps
13, 19, 20 and 22. The figures are set in Helvetica Neue where the system provides it and in Arial or DejaVu Sans
otherwise.

| Item of the manuscript | Script |
|---|---|
| Figure 2 | 18 |
| Figure 3 | 19 |
| Figure 4 | 20 |
| Supplementary Figure 1 | 21 |
| Supplementary Figure 2 | 22 |
| Supplementary Tables 1 to 7 | 23 |

The workbook with Supplementary Tables 1 to 7 of the manuscript, as written by step 23, is included as
[`supplementary/Supplementary_Tables.xlsx`](supplementary/Supplementary_Tables.xlsx).

## Related software

The method used in step 01 to reconcile gene identifiers across Ensembl releases is also available as a standalone
Python package with a command-line tool, [gene-release-align](https://pypi.org/project/gene-release-align/).

## Data availability

No new sequencing data were generated for this study. All datasets are publicly available from the original studies
(Supplementary Table 1 of the manuscript). The integrated atlas (raw counts, harmonised donor and sample metadata,
consensus cell-type labels, the scANVI latent representation and the scANVI model) is available from the
corresponding author on reasonable request.

## Licence

MIT, see [LICENSE](LICENSE).
