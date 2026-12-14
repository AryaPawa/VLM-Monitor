#!/usr/bin/env bash
# Submit the whole first Phase-1 experiment as one dependency chain:
#   identity gate -> smoke -> G0 cache x3 models -> analysis + decision
# Usage (from the repo root, on the login node, after scripts/download_data.sh):
#   bash slurm/submit_phase1_first.sh -p <gpu_partition> -A <account>
# Extra sbatch flags (partition, account, qos, constraint) are passed to every job.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
FLAGS=("$@")
sub() { sbatch --parsable "${FLAGS[@]}" "$@"; }
J0=$(sub slurm/exp0_verify.sbatch)
J1=$(sub --dependency=afterok:$J0 slurm/exp0_smoke.sbatch)
DEPS=""
for M in llava15_7b qwen25vl_7b qwen3vl_8b; do
  J=$(sub --dependency=afterok:$J1 slurm/g0_cache.sbatch "$M")
  DEPS="$DEPS:$J"
  echo "g0_cache $M -> job $J"
done
J3=$(sub --dependency=afterok$DEPS slurm/g0_analysis.sbatch)
echo "exp0_verify $J0 | exp0_smoke $J1 | g0_analysis $J3"
echo "watch: squeue -u \$USER ; tail -f logs/*.log"
