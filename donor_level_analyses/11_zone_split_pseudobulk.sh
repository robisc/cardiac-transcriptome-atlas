#!/bin/bash -l
#SBATCH --job-name=zone_split
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=0-03:00
#SBATCH --output=%x_%j.out
# usage, from the repository root:
#   sbatch donor_level_analyses/11_zone_split_pseudobulk.sh <integrated h5ad> [donor pseudobulk folder]
# Reads only obs columns and the counts rows of the multi-zone donors; the h5ad is never loaded whole.
INPUT=$1
CACHE=${2:-./results/donor_pseudobulk}
echo "input=$INPUT cache=$CACHE start=$(date)"
python -u donor_level_analyses/11_zone_split_pseudobulk.py --input "$INPUT" --cache "$CACHE"
echo "end=$(date)"
