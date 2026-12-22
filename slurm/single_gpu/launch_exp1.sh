#!/usr/bin/env bash
# Exp 1 (compression frontier cache) on a cluster that allows ONE GPU per job. Per model:
#   reuse the 12 G0 cells (CPU) -> NS smoke shards (first SMOKE_N items of every cell) -> smoke merge
#   -> NS full shards -> full merge + accuracy report.
# Usage (repo root, login node), after `python -m cra.data.download --only textvqa` on the login node:
#   GPU_FLAGS="-A ACCOUNT -p GPU_PARTITION --gres=gpu:1" CPU_FLAGS="-A ACCOUNT -p CPU_PARTITION" \
#   MODELS="llava15_7b qwen25vl_7b qwen3vl_8b" NS=4 bash slurm/single_gpu/launch_exp1.sh
# SKIP_REUSE=1 recomputes the G0 cells; SKIP_SMOKE=1 drops the smoke stage. Smoke items are not
# wasted: the full shards resume after them. A rerun of this script resumes every stage.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p logs
: "${GPU_FLAGS:?set GPU_FLAGS, e.g. -A acct -p gpu --gres=gpu:1}" "${CPU_FLAGS:?set CPU_FLAGS, e.g. -A acct -p general}"
NS=${NS:-4}; SMOKE_N=${SMOKE_N:-32}; MODELS=${MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}
EXP=configs/exp1.yaml; K="--kill-on-invalid-dep=yes"
read -r -a G <<< "$GPU_FLAGS"; read -r -a C <<< "$CPU_FLAGS"
[[ -f "${CRA_DATA_DIR:-data}/manifests/textvqa.jsonl" ]] || {
  echo "missing ${CRA_DATA_DIR:-data}/manifests/textvqa.jsonl: run 'python -m cra.data.download --only textvqa' first" >&2; exit 1; }
for M in $MODELS; do
  PREV=""
  if [[ -z ${SKIP_REUSE:-} ]]; then
    R=$(sbatch --parsable "${C[@]}" slurm/single_gpu/reuse1.sbatch configs/g0.yaml "$EXP" "$M"); PREV="--dependency=afterok:$R $K"
  fi
  if [[ -z ${SKIP_SMOKE:-} ]]; then
    S=""; for i in $(seq 0 $((NS-1))); do
      # shellcheck disable=SC2086
      S="$S:$(sbatch --parsable "${G[@]}" $PREV slurm/single_gpu/shard1.sbatch "$EXP" "$M" "$i" "$NS" --limit-per-cell "$SMOKE_N")"; done
    SM=$(sbatch --parsable "${C[@]}" --dependency=afterok$S $K slurm/single_gpu/merge1.sbatch "$EXP" "$M" "$NS" --limit-per-cell "$SMOKE_N")
    PREV="--dependency=afterok:$SM $K"
  fi
  P=""; for i in $(seq 0 $((NS-1))); do
    # shellcheck disable=SC2086
    P="$P:$(sbatch --parsable "${G[@]}" $PREV slurm/single_gpu/shard1.sbatch "$EXP" "$M" "$i" "$NS")"; done
  CM=$(sbatch --parsable "${C[@]}" --dependency=afterok$P $K slurm/single_gpu/merge1.sbatch "$EXP" "$M" "$NS")
  echo "$M exp1_shards=${P#:} exp1_merge=$CM" | tee -a logs/chain_ids.txt
done
