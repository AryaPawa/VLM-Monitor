#!/usr/bin/env bash
#SBATCH --job-name=cra-merge
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# CPU merge of one model:  sbatch [CPU flags] slurm/single_gpu/merge1.sbatch EXP_YAML MODEL NUM_SHARDS [merge flags...]
# If cells are incomplete, the log names the shard(s) that own the missing items ("missing_by_shard").
source slurm/common.sh
EXP=$1; M=$2; N=$3; shift 3
python -m cra.runner.merge --exp "$EXP" --model "$M" --num-shards "$N" "$@"
# accuracy report (all models merged so far); the G0 analysis job writes its own for configs/g0.yaml
if [[ $EXP != *g0.yaml ]]; then python -m cra.runner.exp0_report --exp "$EXP" --models "$M"; fi
# Exp 1: frontier tables (records only: accuracy, token fraction, failure mix per configuration)
if [[ $EXP == *exp1.yaml ]]; then python -m cra.analysis.exp1_frontier --exp "$EXP"; fi
