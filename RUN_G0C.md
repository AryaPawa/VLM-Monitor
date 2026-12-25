# Corrected G0 check: how to run it

What it is and why: `prereg/G0c_preregistration.md`. It needs **no GPU**. It needs the G0 hidden states (`arrays.npz`), which are
only in the G0 results folder on Quartz; the archives sent back so far hold records without them.
Measured with made-up hidden states of the true size: about 6 minutes per model on one CPU core and 2.5 GB of memory, so about 20 minutes
for all three. A laptop may need two to three times that (estimate).

## Before (arya, once)
In `prereg/G0c_preregistration.md`, change `Status: DRAFT` to `Status: COMMITTED <date>, before any new monitor was scored on the
hidden states.` and push it to `main`. The analysis stops with a message until then.

## Way 1 (recommended): on Quartz, CPU partition
In a **new** clone. Do not `git pull` in the Exp 1 or hidden-object folders while their jobs are queued or running.
```bash
cd /N/scratch/$USER
git clone https://github.com/AryaPawa/VLM-Monitor.git vlm-g0c && cd vlm-g0c

# the folder that CONTAINS g0/ (so $CRA_RESULTS_DIR/g0/llava15_7b/pope_adv__pool__b0111/merged/arrays.npz exists)
export CRA_RESULTS_DIR=/path/to/first-clone/results
ls $CRA_RESULTS_DIR/g0/{llava15_7b,qwen25vl_7b,qwen3vl_8b}/pope_adv__pool__b0111/merged/arrays.npz   # must list 3 files

mkdir -p logs && sbatch -A r02230 -p general slurm/g0c_analysis.sbatch
```
Same conda environment (`cra`) and `CRA_MODULES` as before; nothing to install. The job reads the G0 cells and writes only to the new
folder `$CRA_RESULTS_DIR/g0/analysis/g0c/`.

Send back (small):
```bash
tar czf g0c_results_$(date +%m%d).tgz logs/ -C $CRA_RESULTS_DIR/g0/analysis g0c
```

## Way 2: on a laptop (Windows, VS Code PowerShell)
First, on Quartz (same clone and `CRA_RESULTS_DIR` as above): copy only what the check reads, about 3 GB instead of 18 GB.
```bash
source scripts/env.sh
python -m cra.analysis.g0_corrected --export g0_small && tar cf g0_small.tar g0_small
```
Then, on the laptop, with `g0_small.tar` in the repository folder:
```powershell
cd "C:\path\to\VLM Monitor"
git checkout main; git pull
py -3.12 -m venv .venv                       # skip these three lines if .venv already exists
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt; pip install -e . --no-deps

.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
mkdir results -Force; tar -xf g0_small.tar -C results
foreach ($m in "llava15_7b","qwen25vl_7b","qwen3vl_8b") { python -m cra.analysis.g0_corrected --model $m --results-dir results\g0_small }
python -m cra.analysis.g0_corrected --decide --results-dir results\g0_small
```
The result is `results\g0_small\analysis\g0c\G0c_decision.md`. Both ways run the same code on the same numbers.

To try the code without any data: `python -m pytest -q tests/test_g0_corrected.py` (invented data, a few minutes).

## If it stops
* **"needs the hidden states"**: the folder holds records only, or `CRA_RESULTS_DIR` is not the folder that contains `g0/`.
* **"expected 2684" (or 3000, 2000)**: that cell is a smoke merge or incomplete.
* **"G0 is not reproduced"**: these arrays are not the ones behind the published G0. Send the message; do not raise the tolerance.
* **"is not committed"**: see "Before".
* **Out of time or stopped**: a finished model keeps its `g0c_<model>.json`. Run the others with `CRA_MODELS="qwen3vl_8b" sbatch ...`.
