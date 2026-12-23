#!/bin/sh -l
#SBATCH --job-name=convert_and_harmonise_genes
#SBATCH --ntasks=1
#SBATCH --mem=512G
#SBATCH --cpus-per-task=32
#SBATCH --time=1-23:59
python -u atlas_construction/01_convert_and_harmonise_genes.py $1