#!/usr/bin/env bash
#SBATCH --job-name=cra-exp0-verify
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
# Exp 0 identity gate: our custom inference path must reproduce the stock HF model on real data
# (identity cell) before anything else runs.  One model per GPU, in parallel.
source slurm/common.sh
python scripts/check_gpu.py
MODELS=(llava15_7b qwen25vl_7b qwen3vl_8b)
pids=()
for i in "${!MODELS[@]}"; do
  g="${CRA_GPUS[$(( i % CRA_NUM_GPUS ))]}"
  CUDA_VISIBLE_DEVICES="$g" python -m cra.runner.verify_identity --model "${MODELS[$i]}" --device cuda:0 \
    --n-per-task "${CRA_VERIFY_N:-30}" >> "logs/exp0_verify_${MODELS[$i]}.log" 2>&1 &
  pids+=("$!")
done
rc=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "[cra] identity PASS ${MODELS[$i]}"; else echo "[cra] identity FAIL ${MODELS[$i]} (logs/exp0_verify_${MODELS[$i]}.log)"; rc=1; fi
done
exit $rc
