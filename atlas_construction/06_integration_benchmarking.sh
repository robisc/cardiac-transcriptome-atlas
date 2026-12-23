#!/bin/bash -l
#SBATCH --job-name=integration_hyperparameter_benchmarking
#SBATCH --partition=gpu
#SBATCH --gres gpu
#SBATCH --ntasks=1
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --time=9-23:59:59
#SBATCH --output=hp_search/benchmarking/%j/%x_%a.out
echo "I am $SLURM_ARRAY_TASK_ID from job $SLURM_ARRAY_JOB_ID"
python -u atlas_construction/06_integration_benchmarking.py $1 $2 $SLURM_ARRAY_TASK_ID $SLURM_JOB_ID
