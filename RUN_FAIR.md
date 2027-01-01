# Hidden-state runs of Exp 2 and Exp 4, and the fair comparison

Rules: `prereg/FairComparison_preregistration.md` (draft until you lock it). CPU only, no new inference. **Quartz only**: it needs the hidden states of Exp 1 (about 140 GB).

## Before
1. **Copy the hidden states to storage that is not purged.** Quartz Slate-Scratch deletes files that were not opened for 30 days, without a warning.
2. Correct the labels of Exp 1: the `relabel` lines of `RUN_G0C.md`, section "Run again with the corrected labels". If one file is from before and one from after, the comparison stops and says so.
3. Read the rules and change `Status: DRAFT` to `Status: COMMITTED <date>, before any score of an alarm that sees the question.` on `main`. Without that line nothing is fitted.

## Run (CPU partition), in a new clone
```bash
cd /N/scratch/$USER
git clone https://github.com/AryaPawa/VLM-Monitor.git vlm-fair && cd vlm-fair
export CRA_RESULTS_DIR=/path/to/exp1-clone/results      # the folder that CONTAINS exp1/
source scripts/env.sh && python -m cra.exp2.analyze --check   # must say OK, and "0 without hidden states", for all three models
mkdir -p logs
for M in llava15_7b qwen25vl_7b qwen3vl_8b; do
  A=$(sbatch --parsable -A r02230 -p general slurm/exp2_analysis.sbatch $M)
  B=$(sbatch --parsable -A r02230 -p general slurm/exp4_analysis.sbatch $M)
  sbatch -A r02230 -p general --dependency=afterok:$A:$B slurm/fair_comparison.sbatch $M
done
```
The third job of each model starts when its first two have finished. Measured at full size (one core, hidden width 4,096, files already in memory): about 10 minutes for the Exp 2 part, 45 minutes for the Exp 4 part, 10 minutes for the comparison; 7 GB of memory at most. Reading the hidden states from a cluster disk comes on top. The script asks for 12 hours and 48 GB.

When all nine jobs are done:
```bash
python -m cra.exp2.analyze --decide && python -m cra.exp4.analyze --decide && python -m cra.fair.compare --decide
tar czf hidden_state_runs_$(date +%m%d).tgz logs/ -C $CRA_RESULTS_DIR/exp1/analysis exp2 exp4 fair
```
Send back the `.tgz`. It holds scores and tables, no hidden states.

## What comes out (`analysis/fair/`)
* `Fair_decision.md`: the verdicts and all tables. `Fair_decision.json`: the verdicts only. `fair_gains.csv`: every gain with its interval.
* `fair_<model>.json`, `fair_<exp2|exp4>_<model>_scores.npz`, `..._choice.json`: all numbers, the out-of-fold score of every question, and what the dev images chose.

## If it stops
* **"is not committed"**: see "Before", step 3.
* **"missing ... run first"**: that command has not finished. Look at its log.
* **"differ in ['y']"**: one of the files was made with the old labels. Run the named one again.
* **Out of time**: the finished parts stay. Run the rest with `CRA_FITS="exp4" sbatch ... slurm/fair_comparison.sbatch MODEL`; `CRA_FITS=""` runs only the comparison.
