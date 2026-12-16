#!/usr/bin/env bash
#SBATCH --job-name=cra-shard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
# One hash shard of one model on ONE GPU (clusters that allow 1 GPU per job, e.g. IU Quartz h100-single):
#   sbatch [GPU flags] slurm/single_gpu/shard1.sbatch EXP_YAML MODEL SHARD NUM_SHARDS [run_cells flags...]
# Shards of the same cell run concurrently; each only cleans up its own tmp files (chunkstore).
# Resume after a crash: resubmit the identical command.
source slurm/common.sh
EXP=$1; M=$2; S=$3; N=$4; shift 4
python scripts/check_gpu.py
python -m cra.runner.run_cells --exp "$EXP" --model "$M" --shard "$S" --num-shards "$N" --device cuda:0 "$@" \
  >> "logs/$(basename "$EXP" .yaml)_${M}.shard${S}.log" 2>&1
