#!/usr/bin/env bash
# Whole pipeline on CPU with tiny random models and synthetic data (no downloads, ~3 minutes):
# run (2 shards, killed after one chunk, resumed with 3 shards) -> merge -> identity gate.
set -euo pipefail
source "$(dirname "$0")/env.sh"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
python -c "from tests.synthetic_data import make_data_dir; make_data_dir('$TMP/data', n_per_task=8)"
for FAM in llava qwen2_5_vl qwen3_vl; do
  COMMON=(--exp tests/e2e_exp.yaml --model "tiny_$FAM" --tiny "$FAM" --device cpu --data-dir "$TMP/data" --results-dir "$TMP/results")
  python -m cra.runner.run_cells "${COMMON[@]}" --shard 0 --num-shards 2 --max-chunks 1 > "$TMP/run.log"
  for S in 0 1 2; do python -m cra.runner.run_cells "${COMMON[@]}" --shard $S --num-shards 3 >> "$TMP/run.log"; done
  python -m cra.runner.merge --exp tests/e2e_exp.yaml --model "tiny_$FAM" --data-dir "$TMP/data" --results-dir "$TMP/results" > "$TMP/merge.log"
  python -m cra.runner.verify_identity --model "tiny_$FAM" --tiny "$FAM" --device cpu --exp tests/e2e_exp.yaml \
      --n-per-task 4 --data-dir "$TMP/data" --out "$TMP/identity_$FAM.json" > "$TMP/identity.log"
  echo "OK: $FAM run -> resume -> merge -> identity"
done
echo "OK: CPU smoke test passed"
