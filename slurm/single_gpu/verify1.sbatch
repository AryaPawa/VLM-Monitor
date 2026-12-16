#!/usr/bin/env bash
#SBATCH --job-name=cra-verify1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Exp 0 identity gate for ONE model on ONE GPU:  sbatch [GPU flags] slurm/single_gpu/verify1.sbatch MODEL
source slurm/common.sh
python scripts/check_gpu.py
python -m cra.runner.verify_identity --model "$1" --device cuda:0 --n-per-task "${CRA_VERIFY_N:-30}"
