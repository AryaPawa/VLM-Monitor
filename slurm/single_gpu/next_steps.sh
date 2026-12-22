#!/usr/bin/env bash
# Everything that is left after the G0 cache, in one command (repository root, on the LOGIN node):
#
#   git pull
#   ACCOUNT=r02230 GPU_PART=h100-single CPU_PART=general bash slurm/single_gpu/next_steps.sh
#
# 1. downloads TextVQA (login node, once; skipped when its manifest exists);
# 2. checks that the pre-registration is committed and unchanged, and that all 36 G0 cells are merged;
# 3. submits the G0 analysis (CPU partition, no GPU): results/g0/analysis/G0_decision.md;
# 4. launches Exp 1 for all three models (per model: reuse G0 cells -> smoke shards -> merge -> shards -> merge).
# Steps 3 and 4 run at the same time: the analysis needs no GPU and Exp 1 does not touch results/g0.
# Rerunning resumes: finished Exp 1 items are skipped. SKIP_G0=1 skips steps 2-3, SKIP_EXP1=1 skips 1 and 4.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${ACCOUNT:?set ACCOUNT, e.g. ACCOUNT=r02230}" "${GPU_PART:?set GPU_PART, e.g. h100-single}" \
  "${CPU_PART:?set CPU_PART, e.g. general}"
source scripts/env.sh
mkdir -p logs
RES="${CRA_RESULTS_DIR:-results}"; DATA="${CRA_DATA_DIR:-data}"
MODELS=${MODELS:-llava15_7b qwen25vl_7b qwen3vl_8b}
echo "[next] code: $(git rev-parse --short HEAD) $(git log -1 --format=%s)"

# before any job is submitted, so that a failed download can simply be rerun
if [[ -z ${SKIP_EXP1:-} && ! -f "$DATA/manifests/textvqa.jsonl" ]]; then
  echo "[next] downloading TextVQA (once, about 1 GB)"
  python -m cra.data.download --only textvqa
fi

if [[ -z ${SKIP_G0:-} ]]; then
  grep -q '^Status: COMMITTED' prereg/G0_preregistration.md || {
    echo "[next] prereg/G0_preregistration.md is not marked COMMITTED: pull the latest main first" >&2; exit 1; }
  git diff --quiet HEAD -- prereg/ || {
    echo "[next] prereg/ has local edits: the analysis must use the committed thresholds (git checkout prereg/)" >&2; exit 1; }
  n=0; for M in $MODELS; do n=$((n + $({ find "$RES/g0/$M" -path '*/merged/arrays.npz' 2>/dev/null || true; } | wc -l))); done
  want=$((12 * $(wc -w <<< "$MODELS")))
  [[ $n -ge $want ]] || { echo "[next] only $n of $want G0 cells have merged/arrays.npz under $RES/g0" >&2; exit 1; }
  A=$(CRA_MODELS="$MODELS" sbatch --parsable --export=ALL -A "$ACCOUNT" -p "$CPU_PART" slurm/g0_analysis.sbatch)
  echo "[next] G0 analysis job $A -> $RES/g0/analysis/G0_decision.md" | tee -a logs/chain_ids.txt
fi

if [[ -z ${SKIP_EXP1:-} ]]; then
  GPU_FLAGS="-A $ACCOUNT -p $GPU_PART --gres=gpu:1" CPU_FLAGS="-A $ACCOUNT -p $CPU_PART" MODELS="$MODELS" \
    bash slurm/single_gpu/launch_exp1.sh
fi

cat <<EOF
[next] submitted. Watch with:  squeue -u \$USER   and   tail -f logs/*.log
[next] when every job has finished, pack the small result files to send back (no hidden-state arrays):
  tar czf results_g0_exp1_\$(date +%m%d).tgz logs/ $RES/g0/analysis \\
      \$(find $RES/exp1 -path '*/merged/*' \\( -name records.jsonl -o -name summary.json \\)) $RES/exp1/analysis
EOF
