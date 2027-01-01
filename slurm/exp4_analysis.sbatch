#!/usr/bin/env bash
#SBATCH --job-name=cra-exp4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# Exp 4 for one model. CPU only, reads the merged Exp 1 cells (RUN_EXP4.md):  sbatch [CPU flags] slurm/exp4_analysis.sbatch MODEL
M="${1:?usage: sbatch slurm/exp4_analysis.sbatch MODEL}"
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m cra.exp4.analyze --check --model "$M"
for K in ${CRA_MONITORS:-output fusion}; do python -m cra.exp4.analyze --model "$M" --monitor "$K"; done
