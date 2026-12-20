#!/usr/bin/env bash
# Phase-1 first experiment on a cluster that allows ONE GPU per job: per model,
#   identity gate -> NS smoke shards -> smoke merge -> NS G0 shards -> G0 merge,  then the G0 analysis.
# Usage (repo root, login node):
#   GPU_FLAGS="-A ACCOUNT -p GPU_PARTITION --gres=gpu:1" CPU_FLAGS="-A ACCOUNT -p CPU_PARTITION" \
#   MODELS="llava15_7b qwen25vl_7b qwen3vl_8b" NS=4 bash slurm/single_gpu/launch.sh
# SKIP_VERIFY=1 / SKIP_SMOKE=1 drop those stages (e.g. a model that already passed them).
# The G0 analysis needs ALL three models merged. When MODELS is a subset, either pass the job ids of
# the other models' pending merges (DEP_EXTRA=":123:456") or set SKIP_ANALYSIS=1 and submit
# slurm/g0_analysis.sbatch yourself once every model is merged.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
: "${GPU_FLAGS:?set GPU_FLAGS, e.g. -A acct -p gpu --gres=gpu:1}" "${CPU_FLAGS:?set CPU_FLAGS, e.g. -A acct -p general}"
NS=${NS:-4}; MODELS=${MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}; K="--kill-on-invalid-dep=yes"
read -r -a G <<< "$GPU_FLAGS"; read -r -a C <<< "$CPU_FLAGS"
D="${DEP_EXTRA:-}"
for M in $MODELS; do
  PREV=""
  if [[ -z ${SKIP_VERIFY:-} ]]; then
    V=$(sbatch --parsable "${G[@]}" slurm/single_gpu/verify1.sbatch "$M"); PREV="--dependency=afterok:$V $K"
  fi
  if [[ -z ${SKIP_SMOKE:-} ]]; then
    S=""; for i in $(seq 0 $((NS-1))); do
      # shellcheck disable=SC2086
      S="$S:$(sbatch --parsable "${G[@]}" $PREV slurm/single_gpu/shard1.sbatch configs/exp0_smoke.yaml "$M" "$i" "$NS" --limit-per-cell 200)"; done
    SM=$(sbatch --parsable "${C[@]}" --dependency=afterok$S $K slurm/single_gpu/merge1.sbatch configs/exp0_smoke.yaml "$M" "$NS" --limit-per-cell 200)
    PREV="--dependency=afterok:$SM $K"
  fi
  P=""; for i in $(seq 0 $((NS-1))); do
    # shellcheck disable=SC2086
    P="$P:$(sbatch --parsable "${G[@]}" $PREV slurm/single_gpu/shard1.sbatch configs/g0.yaml "$M" "$i" "$NS")"; done
  CM=$(sbatch --parsable "${C[@]}" --dependency=afterok$P $K slurm/single_gpu/merge1.sbatch configs/g0.yaml "$M" "$NS")
  D="$D:$CM"; echo "$M g0_shards=${P#:} g0_merge=$CM" | tee -a logs/chain_ids.txt
done
if [[ -z ${SKIP_ANALYSIS:-} ]]; then
  A=$(sbatch --parsable "${C[@]}" --dependency=afterok$D $K slurm/g0_analysis.sbatch)
  echo "analysis=$A (models: ${CRA_MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b})" | tee -a logs/chain_ids.txt
fi
