#!/usr/bin/env bash
#SBATCH --job-name=cra-g0-analysis
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only: probes, cross-fitting, 10,000-draw cluster bootstrap, Holm, and the pre-registered G0 decision.
# If your cluster has no CPU partition, add --gres=gpu:1 (the GPU is unused).
source slurm/common.sh
read -r -a MODELS <<< "${CRA_MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}"
for M in "${MODELS[@]}"; do
  python -m cra.analysis.g0 --exp configs/g0.yaml --model "$M"
done
python -m cra.analysis.gate --exp configs/g0.yaml --models "${MODELS[@]}"
python -m cra.runner.exp0_report --exp configs/g0.yaml --models "${MODELS[@]}"
echo "[cra] decision: results/g0/analysis/G0_decision.md"
