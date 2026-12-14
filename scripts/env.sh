#!/usr/bin/env bash
# Shared environment for every script (sourced, not executed). Override any variable before sourcing.
#   CRA_ENV         conda env name                 (default: cra)
#   CRA_MODULES     modules to `module load` first (default: none), e.g. "anaconda3/2024.10"
#   CRA_DATA_DIR    datasets + manifests          (default: <repo>/data)
#   CRA_RESULTS_DIR caches, merged cells, analysis (default: <repo>/results)
#   HF_HOME         Hugging Face cache (weights)   (default: <repo>/hf_cache)
#   CRA_NO_CONDA=1  skip conda; use the Python environment that is already active
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPO_DIR
cd "$REPO_DIR" || return 1
if [[ -n "${CRA_MODULES:-}" ]]; then
  # shellcheck disable=SC2086
  module load $CRA_MODULES
fi
if [[ "${CRA_NO_CONDA:-0}" == "1" ]]; then
  :  # caller already activated a Python environment (venv or other); use it as is
else
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found on PATH (set CRA_MODULES to load it, install Miniforge, or set CRA_NO_CONDA=1)" >&2
    return 1 2>/dev/null || exit 1
  fi
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  if [[ "${CRA_SKIP_ACTIVATE:-0}" != "1" ]]; then
    conda activate "${CRA_ENV:-cra}"
  fi
fi
export HF_HOME="${HF_HOME:-$REPO_DIR/hf_cache}"
export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
mkdir -p "$REPO_DIR/logs"
