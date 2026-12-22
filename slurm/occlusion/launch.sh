#!/usr/bin/env bash
# Hidden-object test: everything in one command (login node, root of a SEPARATE clone; see RUN_OCCLUSION.md).
#
#   ACCOUNT=r02230 GPU_PART=h100-single CPU_PART=general bash slurm/occlusion/launch.sh
#
# 1. checks that scoring is allowed (pre-registration committed, 100-picture check done and passed);
# 2. builds the image set (CPU, about 2 GB of downloads) and checks it is the pre-registered one;
# 3. per model: one smoke job (first SMOKE_N questions of every setting) -> smoke merge -> NS full shards -> merge;
#    the full shards skip what the smoke job already answered;
# 4. after all merges: the CPU analysis -> <results>/occlusion/analysis/occlusion_decision.md.
# GPU jobs carry --nice, so other jobs of the same user (Exp 1) go first. Rerunning resumes. DRY_RUN=1 only prints.
set -euo pipefail
shopt -s inherit_errexit  # a refused sbatch inside $(...) stops the script
cd "$(dirname "$0")/../.."
: "${ACCOUNT:?set ACCOUNT, e.g. ACCOUNT=r02230}" "${GPU_PART:?set GPU_PART, e.g. h100-single}" \
  "${CPU_PART:?set CPU_PART, e.g. general}"
source scripts/env.sh
# The conda env may hold an editable install of ANOTHER clone: this clone's code has to win, here and in every job.
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
FROM=$(python -c 'import cra, os; print(os.path.realpath(os.path.dirname(os.path.dirname(cra.__file__))))')
[[ "$FROM" == "$(pwd -P)" ]] || { echo "[occ] python imports cra from $FROM, not from this clone" >&2; exit 1; }

EXP=configs/occlusion.yaml
NS=${NS:-4}; SMOKE_N=${SMOKE_N:-32}; NICE=${NICE:-1000}; MODELS=${MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}
DATA="${CRA_DATA_DIR:-$PWD/data}"; RES="${CRA_RESULTS_DIR:-$PWD/results}"
G=(-A "$ACCOUNT" -p "$GPU_PART" --gres=gpu:1 --nice="$NICE"); C=(-A "$ACCOUNT" -p "$CPU_PART"); K=--kill-on-invalid-dep=yes
# Every shard keeps its encoded images on the GPU and reuses them in all 6 settings (cra.runner.run_cells.EncodeCache).
# 2,000 images x up to 10 MB (Qwen3-VL) do not fit in the default 16 GB; 32 GB fits next to a 7-8B model on 80 GB.
export CRA_ENCODE_CACHE_GB="${CRA_ENCODE_CACHE_GB:-32}"
mkdir -p logs
echo "[occ] code: $(git rev-parse --short HEAD) | data: $DATA | results: $RES/occlusion"
[[ -f "$DATA/models_lock.json" ]] || { echo "[occ] no $DATA/models_lock.json: set CRA_DATA_DIR and HF_HOME to the folders of the G0 runs" >&2; exit 1; }
[[ -z "$(git status --porcelain -- prereg/ configs/ cra/)" ]] || { echo "[occ] local edits in prereg/, configs/ or cra/: use the committed code" >&2; exit 1; }
python - "$DATA/models_lock.json" $MODELS <<'PY'
# compute nodes are offline: the exact weights of the G0 runs must be in HF_HOME before any job is queued
import json, os, pathlib, sys
from huggingface_hub import snapshot_download
lock = json.load(open(sys.argv[1], encoding="utf-8"))
for m in sys.argv[2:]:
    try:
        d = snapshot_download(lock[m]["hf_id"], revision=lock[m]["sha"], local_files_only=True)
        assert any(pathlib.Path(d).glob("*.safetensors")), "no weights"
    except Exception as e:
        sys.exit(f"[occ] {m} is not in HF_HOME={os.environ['HF_HOME']} ({type(e).__name__}): set HF_HOME to the folder of the G0 runs")
print("[occ] model weights found in", os.environ["HF_HOME"])
PY
python -m cra.occlusion.analyze --check-only
python -m cra.occlusion.build

submit() {  # prints the job id
  if [[ -n ${DRY_RUN:-} ]]; then echo "sbatch $*" >&2; echo "J$RANDOM"; else sbatch --parsable "$@"; fi
}
shards() {  # shards MODEL NUM_SHARDS DEPENDENCY [run_cells flags...] -> ":id:id..."
  local m=$1 n=$2 dep=$3 ids="" i id; shift 3
  for i in $(seq 0 $((n-1))); do
    id=$(submit "${G[@]}" ${dep:+"$dep" "$K"} slurm/single_gpu/shard1.sbatch "$EXP" "$m" "$i" "$n" --data-dir "$DATA/occlusion" "$@")
    ids="$ids:$id"
  done
  echo "$ids"
}
ALL=""
for M in $MODELS; do
  DEP=""
  if [[ -z ${SKIP_SMOKE:-} ]]; then
    S=$(shards "$M" 1 "" --limit-per-cell "$SMOKE_N")
    SM=$(submit "${C[@]}" --dependency="afterok$S" "$K" slurm/occlusion/merge.sbatch "$M" 1 --limit-per-cell "$SMOKE_N")
    DEP="--dependency=afterok:$SM"
  fi
  P=$(shards "$M" "$NS" "$DEP")
  CM=$(submit "${C[@]}" --dependency="afterok$P" "$K" slurm/occlusion/merge.sbatch "$M" "$NS")
  ALL="$ALL:$CM"
  echo "$M occlusion_shards=${P#:} occlusion_merge=$CM" | tee -a logs/chain_ids.txt
done
A=$(submit "${C[@]}" --dependency="afterok$ALL" "$K" slurm/occlusion/analyze.sbatch $MODELS)
echo "occlusion_analysis=$A -> $RES/occlusion/analysis/occlusion_decision.md" | tee -a logs/chain_ids.txt
cat <<MSG
[occ] submitted. Watch with:  squeue -u \$USER   and   tail -f logs/occlusion_*.log
[occ] when every job has finished, pack the small files to send back (no hidden-state arrays):
  tar czf results_occlusion_\$(date +%m%d).tgz logs/ $RES/occlusion/analysis $DATA/occlusion/build_report.json \\
      \$(find $RES/occlusion -path '*/merged/*' \\( -name records.jsonl -o -name summary.json \\))
MSG
