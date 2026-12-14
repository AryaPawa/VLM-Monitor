#!/usr/bin/env bash
#SBATCH --job-name=cra-exp0-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# Exp 0 smoke: first 200 items of each G0 cell, all three models in turn, 3 GPU workers each.
# Catches loader / prompt / parsing problems before the full G0 run.  Safe to resubmit (resumes).
source slurm/common.sh
for MODEL in ${CRA_MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}; do
  run_on_gpus "exp0_smoke_${MODEL}" python -m cra.runner.run_cells --exp configs/exp0_smoke.yaml --model "$MODEL" --limit-per-cell 200
  python -m cra.runner.merge --exp configs/exp0_smoke.yaml --model "$MODEL" --limit-per-cell 200
done
python -m cra.runner.exp0_report --exp configs/exp0_smoke.yaml --models ${CRA_MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}
