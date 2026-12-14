#!/usr/bin/env bash
# Create the conda env from scratch and run the CPU test suite.  Run on a LOGIN node (needs internet).
#   bash scripts/setup_env.sh
set -euo pipefail
CRA_SKIP_ACTIVATE=1 source "$(dirname "$0")/env.sh"
ENV="${CRA_ENV:-cra}"
if conda env list | awk '{print $1}' | grep -qx "$ENV"; then
  echo "conda env '$ENV' exists; reusing it"
else
  conda create -y -n "$ENV" -c conda-forge python=3.12 pip
fi
conda activate "$ENV"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip check
python - <<'PY'
import torch, transformers, datasets
print("torch", torch.__version__, "cuda build", torch.version.cuda, "| transformers", transformers.__version__,
      "| datasets", datasets.__version__)
PY
echo "running the CPU test suite (about 5 minutes) ..."
python -m pytest -q tests
echo "OK: environment '$ENV' is ready"
