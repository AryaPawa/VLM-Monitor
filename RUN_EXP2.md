# Exp 2: how to run it

What it is and the rules: `prereg/Exp2_preregistration.md`. CPU only, no new inference. It reads the Exp 1 cache.

**Results folders from before 1 January 2027 hold 314 wrong labels.** Correct them first, or the numbers will not match the report: `RUN_G0C.md`, section "Run again with the corrected labels" (the `relabel` line for `exp1`).

| Part | Needs | Where |
|---|---|---|
| `--check` | records | anywhere |
| `--monitor output` | records only (small) | laptop or Quartz |
| `--monitor fusion`, `--monitor probe` | hidden states (`arrays.npz`, ~140 GB for Exp 1) | Quartz |
| `--decide` | the result files of all three models | anywhere |

Measured at the true size on invented labels and hidden states (one CPU core, LLaVA, 13 configurations): `output` 2 minutes and 2 GB of memory,
`fusion` 7 minutes and 6 GB. `probe` does the same work as `fusion`. Reading the arrays from a cluster disk adds to that.

## Before
`--check` first: it lists every cell that is missing, a smoke merge, from another configuration or misaligned, and scores nothing.
Then, in `prereg/Exp2_preregistration.md`, change `Status: DRAFT` to `Status: COMMITTED <date>, before Exp 2 was run on real scores.` on `main`.

## Laptop (Windows, VS Code PowerShell)
`$R` is the folder that contains `llava15_7b`, `qwen25vl_7b` and `qwen3vl_8b` (inside the unpacked results: `results\exp1`).
```powershell
cd "C:\path\to\VLM Monitor"
git checkout main; git pull
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
$R = "results\exp1"
python -m cra.exp2.analyze --check --results-dir $R
foreach ($m in "llava15_7b","qwen25vl_7b","qwen3vl_8b") { python -m cra.exp2.analyze --model $m --monitor output --results-dir $R }
python -m cra.exp2.analyze --decide --results-dir $R
```
The verdict stays INCOMPLETE until all three models are there; the tables for the finished models are already final.

## Quartz (CPU partition), in a new clone
Do not `git pull` in a folder whose jobs are queued or running.
```bash
cd /N/scratch/$USER
git clone https://github.com/AryaPawa/VLM-Monitor.git vlm-exp2 && cd vlm-exp2
export CRA_RESULTS_DIR=/path/to/exp1-clone/results      # the folder that CONTAINS exp1/
source scripts/env.sh && python -m cra.exp2.analyze --check   # must say OK for the models you submit
mkdir -p logs
for M in llava15_7b qwen25vl_7b qwen3vl_8b; do sbatch -A r02230 -p general slurm/exp2_analysis.sbatch $M; done
# when all jobs are done:
python -m cra.exp2.analyze --decide
tar czf exp2_results_$(date +%m%d).tgz logs/ -C $CRA_RESULTS_DIR/exp1/analysis exp2
```
One job per model; they do not depend on each other. The jobs only read the Exp 1 cells and write to `$CRA_RESULTS_DIR/exp1/analysis/exp2/`.

## If it stops
* **"a smoke merge?"**: that cell holds only the test rows. Rerun the full shards and the merge of Exp 1 for that model.
* **"needs the hidden states"**: only the records are in this folder; use `--monitor output` or run on Quartz.
* **"x the nominal number of tokens", "belong to another", "identical to full budget"**: the cell is not what its name says. Send the message.
* **"is not committed"**: see "Before".
