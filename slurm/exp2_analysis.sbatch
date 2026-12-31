#!/usr/bin/env bash
#SBATCH --job-name=cra-exp2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
# Exp 2 for one model. CPU only, reads the merged Exp 1 cells (RUN_EXP2.md):  sbatch [CPU flags] slurm/exp2_analysis.sbatch MODEL
M="${1:?usage: sbatch slurm/exp2_analysis.sbatch MODEL}"
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m cra.exp2.analyze --check --model "$M"
for K in ${CRA_MONITORS:-output fusion probe}; do python -m cra.exp2.analyze --model "$M" --monitor "$K"; done
