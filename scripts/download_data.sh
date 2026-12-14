#!/usr/bin/env bash
# Download + build all G0 datasets and the three models.  Run on a LOGIN / transfer node (needs internet).
# Idempotent: finished steps are skipped (data/markers/*.done); re-run after any network failure.
#   bash scripts/download_data.sh            # everything
#   bash scripts/download_data.sh --no-models
set -euo pipefail
source "$(dirname "$0")/env.sh"
python -m cra.data.download --all
if [[ "${1:-}" != "--no-models" ]]; then
  python -m cra.data.download_models --models llava15_7b qwen25vl_7b qwen3vl_8b
fi
echo "OK: data in ${CRA_DATA_DIR:-$REPO_DIR/data}, weights in $HF_HOME"
