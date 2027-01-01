#!/usr/bin/env bash
#SBATCH --job-name=cra-exp3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Experiment 3 for one model, CPU only (RUN_EXP3.md):  sbatch [CPU flags] slurm/exp3_analysis.sbatch MODEL
M="${1:?usage: sbatch slurm/exp3_analysis.sbatch MODEL}"
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m cra.exp3.analyze --model "$M"
