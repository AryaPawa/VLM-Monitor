#!/usr/bin/env bash
#SBATCH --job-name=cra-g0-cache
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --signal=B:USR1@300
# G0 cache for ONE model: all G0 cells, 3 GPU workers (hash-sharded items), then merge.
#   sbatch [-p PARTITION -A ACCOUNT] slurm/g0_cache.sbatch qwen25vl_7b
# Resume: resubmit the identical command (or let --requeue do it). Finished chunks are never redone.
MODEL="${1:?usage: sbatch slurm/g0_cache.sbatch MODEL [EXP_YAML]}"
EXP="${2:-configs/g0.yaml}"
source slurm/common.sh
trap on_timeout USR1
python scripts/check_gpu.py
# run_on_gpus blocks in the `wait` builtin, which the USR1 trap can interrupt
run_on_gpus "g0_${MODEL}" python -m cra.runner.run_cells --exp "$EXP" --model "$MODEL"
python -m cra.runner.merge --exp "$EXP" --model "$MODEL" --num-shards "$CRA_NUM_GPUS"
echo "[cra] G0 cache complete for $MODEL $(date -Is)"
