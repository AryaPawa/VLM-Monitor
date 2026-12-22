# What to run next on IU Quartz (22 Dec 2026)

Status: the G0 cache is merged for all three models (36 cells, 0 errors) and the G0 pre-registration is
committed (`68068a7`). Two things are left on the cluster: the **G0 analysis** (CPU only) and **Exp 1**
(GPU). Both start from one command. Everything else (tests, the Exp 1 accuracy tables) runs on a laptop.

## The one command (login node, repository root)

```bash
git pull                                   # needs main at or after the "Exp 1 checks" PR
ACCOUNT=r02230 GPU_PART=h100-single CPU_PART=general bash slurm/single_gpu/next_steps.sh
```

If you put data or results on scratch, export the same variables as before first
(`CRA_DATA_DIR`, `CRA_RESULTS_DIR`, `HF_HOME`; README Section 1).

What it does, in order:

1. Downloads TextVQA once on the login node (about 1 GB; skipped if `data/manifests/textvqa.jsonl` exists).
   This comes first, so a failed download leaves no job behind.
2. Checks that `prereg/G0_preregistration.md` says `Status: COMMITTED`, that `prereg/` has no local edits,
   and that all 36 G0 cells have `merged/arrays.npz`. It stops with a message if not.
3. Submits `slurm/g0_analysis.sbatch` to the CPU partition (16 CPUs, 64 GB, up to 4 h, no GPU). Output:
   `results/g0/analysis/G0_decision.md` (the pre-registered GO / AMBIGUOUS / NO-GO) plus per-model JSON.
4. Runs `slurm/single_gpu/launch_exp1.sh` for all three models. Per model: copy the 12 G0 cells (CPU, minutes)
   -> 4 one-GPU smoke shards (first 32 items of every cell) -> smoke merge -> 4 one-GPU full shards -> merge,
   accuracy report and frontier tables. Roughly 7 to 10 GPU-hours in total; 0.5 to 1 hour per full
   shard, plus queue time.

Steps 3 and 4 run at the same time. Watch with `squeue -u $USER` and `tail -f logs/*.log` (the
`chunk_committed` lines give an ETA per cell). Rerunning the command resumes; `SKIP_G0=1` or `SKIP_EXP1=1`
runs only the other half.

## The same steps by hand

```bash
source scripts/env.sh                                        # activates the "cra" env, sets HF_HOME
grep '^Status' prereg/G0_preregistration.md                  # must say COMMITTED
find results/g0 -path '*/merged/arrays.npz' | wc -l          # must print 36
sbatch -A r02230 -p general slurm/g0_analysis.sbatch
python -m cra.data.download --only textvqa                   # login node, once
GPU_FLAGS="-A r02230 -p h100-single --gres=gpu:1" CPU_FLAGS="-A r02230 -p general" \
  bash slurm/single_gpu/launch_exp1.sh
```

## What to send back when all jobs are done

Small text files only (the hidden-state arrays stay on the cluster):

```bash
tar czf results_g0_exp1_$(date +%m%d).tgz logs/ results/g0/analysis \
    $(find results/exp1 -path '*/merged/*' \( -name records.jsonl -o -name summary.json \)) results/exp1/analysis
```

The G0 decision can be sent on its own as soon as the analysis job ends:
`tar czf g0_analysis.tgz results/g0/analysis logs/cra-g0-analysis-*.out`.

## While jobs are queued or running

Do not `git pull` in the folder the jobs were submitted from: queued jobs read the code when they start, so
one run would mix two versions. For anything new, use a second clone and point `CRA_DATA_DIR` and `HF_HOME`
at the existing folders.

## If something fails

* **The G0 analysis job fails**: send `logs/cra-g0-analysis-<jobid>.out`. Do not edit `prereg/`.
* **An Exp 1 merge reports missing items**: its log line `missing_by_shard` names the shard(s); resubmit
  that shard with the same command (it resumes), or rerun `next_steps.sh` with `SKIP_G0=1`.
* **TextVQA download fails** (dataset layout on Hugging Face changed): send the error; the G0 analysis is
  unaffected, and Exp 1 can start on the other three tasks only if we say so.
* **Smoke merge flags `CHECK`** in `results/exp1/analysis/exp0_accuracy.md`: a full-budget accuracy differs
  from its published reference. The G0 cells already passed this, so the new TextVQA cells are the ones to
  look at; send the file.

## On a laptop (Windows PowerShell), no GPU

```powershell
git pull
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt; pip install -e . --no-deps
$env:PYTHONUTF8 = "1"
python -m pytest -q tests                                     # about 5 to 10 minutes
# after unpacking the tarball from the cluster:
python -m cra.analysis.exp1_frontier --exp configs/exp1.yaml --results-dir results\exp1
```
