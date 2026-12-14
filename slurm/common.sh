#!/usr/bin/env bash
# Sourced by every sbatch file.  Compute nodes run OFFLINE: everything was downloaded on the login node.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit jobs from the repository root}"
source scripts/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# GPUs SLURM gave this job (physical ids or 0..n-1 under cgroups); one worker per GPU.
IFS=',' read -r -a CRA_GPUS <<< "${CUDA_VISIBLE_DEVICES:-0}"
export CRA_NUM_GPUS="${#CRA_GPUS[@]}"
echo "[cra] job=${SLURM_JOB_ID:-local} node=$(hostname) gpus=${CUDA_VISIBLE_DEVICES:-none} restarts=${SLURM_RESTART_COUNT:-0} $(date -Is)"

# run_on_gpus LOGPREFIX CMD...   -> runs CMD once per GPU with "--shard i --num-shards N",
# waits for all, returns non-zero if any worker failed.  Re-running resumes (committed chunks are kept).
run_on_gpus() {
  local prefix="$1"; shift
  local pids=() i rc=0
  for i in "${!CRA_GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES="${CRA_GPUS[$i]}" "$@" --shard "$i" --num-shards "$CRA_NUM_GPUS" --device cuda:0 \
      >> "logs/${prefix}.shard${i}.log" 2>&1 &
    pids+=("$!")
  done
  CRA_WORKER_PIDS="${pids[*]}"
  export CRA_WORKER_PIDS
  for i in "${!pids[@]}"; do
    if ! wait "${pids[$i]}"; then
      echo "[cra] worker $i FAILED, see logs/${prefix}.shard${i}.log" >&2
      rc=1
    fi
  done
  return $rc
}

# On the pre-timeout signal: stop workers (at most one uncommitted chunk is lost) and requeue.
on_timeout() {
  echo "[cra] time limit near: stopping workers and requeueing $(date -Is)"
  # shellcheck disable=SC2086
  kill ${CRA_WORKER_PIDS:-} 2>/dev/null || true
  sleep 5
  scontrol requeue "$SLURM_JOB_ID" || echo "[cra] requeue refused: resubmit the same sbatch command; it resumes"
  exit 0
}
