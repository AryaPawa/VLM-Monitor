#!/usr/bin/env bash
#SBATCH --job-name=cra-fair
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# Fair comparison for one model, after slurm/exp2_analysis.sbatch and slurm/exp4_analysis.sbatch (RUN_FAIR.md):  sbatch [CPU flags] slurm/fair_comparison.sbatch MODEL
M="${1:?usage: sbatch slurm/fair_comparison.sbatch MODEL}"
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
for E in ${CRA_FITS-exp2 exp4}; do python -m cra.fair.compare --model "$M" --fit "$E"; done
python -m cra.fair.compare --model "$M"
