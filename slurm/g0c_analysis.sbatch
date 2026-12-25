#!/usr/bin/env bash
#SBATCH --job-name=cra-g0c-analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
# Corrected G0 check. CPU only, reads the merged G0 cells (RUN_G0C.md):  sbatch [CPU flags] slurm/g0c_analysis.sbatch
source slurm/common.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
read -r -a MODELS <<< "${CRA_MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}"
for M in "${MODELS[@]}"; do python -m cra.analysis.g0_corrected --model "$M"; done
python -m cra.analysis.g0_corrected --decide
