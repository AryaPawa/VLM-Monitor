# Exp 4: how to run it

What it is and the rules: `prereg/Exp4_preregistration.md`. CPU only, no new inference. It reads the Exp 1 cache, like Exp 2.

**Results folders from before 1 January 2027 hold 314 wrong labels.** Correct them first, or the numbers will not match the report: `RUN_G0C.md`, section "Run again with the corrected labels" (the `relabel` line for `exp1`).

| Part | Needs | Where |
|---|---|---|
| `--check` | records | anywhere |
| `--monitor output` (headline) | records only (small) | laptop or Quartz |
| `--monitor fusion` | hidden states (`arrays.npz`, ~140 GB for Exp 1) | Quartz |
| `--decide` | the result files of all three models | anywhere |

Measured on the real records with made-up labels, one CPU core per model: `output` 15 minutes and 2 GB of memory for each model.
`fusion`: about 1 hour and 7 GB per model. That is an estimate: the choices on the dev images and the first of 5 folds took 8 minutes with made-up hidden
states of the true size; reading the arrays from a cluster disk adds to it.

## Before
`--check` first: it lists every cell that is not what it should be, and scores nothing.
Then read `prereg/Exp4_preregistration.md` and change `Status: DRAFT` to `Status: COMMITTED <date>, before Exp 4 was run on real labels.` on `main`.
Without that line nothing is scored.

## Laptop (Windows, VS Code PowerShell)
`$R` is the folder that contains `llava15_7b`, `qwen25vl_7b` and `qwen3vl_8b` (inside the unpacked results: `results\exp1`).
```powershell
cd "C:\path\to\VLM Monitor"
git checkout main; git pull
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
$R = "results\exp1"
python -m cra.exp4.analyze --check --results-dir $R
foreach ($m in "llava15_7b","qwen25vl_7b","qwen3vl_8b") { python -m cra.exp4.analyze --model $m --monitor output --results-dir $R }
python -m cra.exp4.analyze --decide --results-dir $R
```

## Quartz (CPU partition), in a new clone
Do not `git pull` in a folder whose jobs are queued or running.
```bash
cd /N/scratch/$USER
git clone https://github.com/AryaPawa/VLM-Monitor.git vlm-exp4 && cd vlm-exp4
export CRA_RESULTS_DIR=/path/to/exp1-clone/results      # the folder that CONTAINS exp1/
source scripts/env.sh && python -m cra.exp4.analyze --check   # must say OK for the models you submit
mkdir -p logs
for M in llava15_7b qwen25vl_7b qwen3vl_8b; do sbatch -A r02230 -p general slurm/exp4_analysis.sbatch $M; done
# when all jobs are done:
python -m cra.exp4.analyze --decide
tar czf exp4_results_$(date +%m%d).tgz logs/ -C $CRA_RESULTS_DIR/exp1/analysis exp4
```
One job per model; they do not depend on each other. The jobs only read the Exp 1 cells and write to `$CRA_RESULTS_DIR/exp1/analysis/exp4/`.

## Exp 4c: the smallest budget that can be certified (optional part of the plan)
Rules: `prereg/Exp4c_preregistration.md`. It reads the `_output_scores.npz` files that `--monitor output` wrote for all three models. No GPU, about 3 minutes on 3 cores.
```powershell
python -m cra.exp4.ladder --results-dir $R
```

## What comes out (`analysis/exp4/`)
* `Exp4c_ladder.md`, `.json`, `exp4c_ladder.csv`: how small a budget n labels can certify, with and without an alarm.
* `Exp4_decision.md`: verdicts of P4a, P4b and gate G4, and all tables (Table 2 of the paper). `Exp4_decision.json`: the verdicts only.
* `exp4_label_curves.csv`: certified limit against n for every monitor (Figure 5).
* `exp4_<model>_<monitor>.json` and `_scores.npz`: every number, and the out-of-fold score of every question.

## If it stops
* **"is not committed"**: see "Before".
* **"needs the hidden states"**: only the records are in this folder; use `--monitor output` or run on Quartz.
* **"a smoke merge?", "belong to another", "nominal number of tokens"**: the cell is not what its name says. Send the message.
* **"other pre-registered values"**: a result file is older than the numbers in `Exp4_thresholds.yaml`. Run that model again.
