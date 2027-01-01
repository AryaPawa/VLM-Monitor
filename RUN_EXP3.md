# Experiment 3: does the hidden state notice that the evidence is gone?

Rules: `prereg/Exp3_preregistration.md` (**draft: it does not run before arya locks it**). CPU only, no new inference. **Quartz only**: it needs the hidden states of the POPE cells of Exp 1. It does not wait for the corrected labels: they change no POPE
question.

## Run, in a new clone
```bash
cd /N/scratch/$USER
git clone https://github.com/AryaPawa/VLM-Monitor.git vlm-exp3 && cd vlm-exp3
export CRA_RESULTS_DIR=/path/to/exp1-clone/results      # the folder that CONTAINS exp1/
source scripts/env.sh && python -m cra.exp3.analyze --check      # must say OK for all three models
mkdir -p logs
for M in llava15_7b qwen25vl_7b qwen3vl_8b; do sbatch -A r02230 -p general slurm/exp3_analysis.sbatch $M; done
```
Measured at full size on made-up data (one core, hidden width 4,096): about 10 minutes and 4 GB per model. Reading the hidden states from a cluster disk comes on top. The script asks for 12 hours and 48 GB.

When all three jobs are done:
```bash
python -m cra.exp3.analyze --decide
tar czf exp3_$(date +%m%d).tgz logs/ -C $CRA_RESULTS_DIR/exp1/analysis exp3
```
Send back the `.tgz`. It holds scores and tables, no hidden states.

## What comes out (`analysis/exp3/`)
* `Exp3_decision.md`: the verdict of each model and all tables. `Exp3_decision.json`: the verdicts only. `exp3_gains.csv`: every gain with its bounds (for the figure).
* `exp3_<model>.json`, `exp3_<model>_scores.npz`: all numbers, what the dev images chose, and the out-of-fold score of every question.

## If it stops
* **"is not committed"**: the rules are not locked yet, or the clone is older than the lock (`git pull`).
* **"no arrays.npz"**: `CRA_RESULTS_DIR` points to a copy without the hidden states, or the files were purged.
* **"do not follow from the mask and the seed"**: the masks of a cell do not belong to its records. Do not go on; send the message.
