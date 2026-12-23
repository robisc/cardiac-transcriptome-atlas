#!/bin/bash -l
#SBATCH --job-name=hp_search_integration_models
#SBATCH --partition=gpu
#SBATCH --gres gpu
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --time=1-23:00
#SBATCH --output=hp_search/%j/%x_%a.out
echo "I am $SLURM_ARRAY_TASK_ID from job $SLURM_ARRAY_JOB_ID"
python -u atlas_construction/05_integration_hyperparameter_search.py $1 $2 $SLURM_ARRAY_TASK_ID $SLURM_JOB_ID