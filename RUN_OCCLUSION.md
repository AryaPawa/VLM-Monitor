# Hidden-object test on IU Quartz

Runs beside Exp 1 and does not touch it: separate clone, separate results folder (`results/occlusion`), lower
queue priority. **Do not run `git pull` in the Exp 1 folder for this**: queued Exp 1 jobs read that checkout.

Needs: the G0 model weights that are already on the cluster, about 5 to 7 GPU-hours in total for the three models
(estimated from the G0 speed), and about 60 GB of free scratch (57 GB results, 2 GB images).

## Before (arya, on a laptop, once)
1. Open `human_check.html` in a browser, answer the 100 pictures, download `human_check.csv`, and commit it as
   `prereg/occlusion_human_check.csv`.
2. In `prereg/occlusion_preregistration.md`, change the `Status:` line to `Status: COMMITTED <date>, before any
   monitor was scored on these images.` and push both to `main`.

The launcher stops with a message if either is missing.

## The run (login node)
```bash
cd /N/scratch/$USER                                    # any folder outside the Exp 1 clone
git clone https://github.com/AryaPawa/VLM-Monitor.git vlm-occlusion && cd vlm-occlusion

export CRA_DATA_DIR=/path/to/exp1-clone/data           # the SAME folders the G0 / Exp 1 runs use
export HF_HOME=/path/to/exp1-clone/hf_cache            # (if you exported other values there, use those)
# results go to ./results here; export CRA_RESULTS_DIR to put them on a bigger disk

ACCOUNT=r02230 GPU_PART=h100-single CPU_PART=general bash slurm/occlusion/launch.sh
```
Use the same conda environment as before (`cra`); set `CRA_MODULES` as before if conda needs a module. Nothing has
to be installed. `DRY_RUN=1` in front of the last command prints the jobs without submitting them.

The launcher downloads 500 COCO images, makes the covered versions in `$CRA_DATA_DIR/occlusion`, checks that the
question list is the pre-registered one, then submits, per model: 4 smoke shards, a merge, 4 full shards, a merge.
After the third merge, one CPU job runs the analysis. Rerunning the same command resumes.

## Send back
```bash
R=${CRA_RESULTS_DIR:-results}/occlusion
tar czf results_occlusion_$(date +%m%d).tgz logs/ $R/analysis $CRA_DATA_DIR/occlusion/build_report.json \
    $(find $R -path '*/merged/*' \( -name records.jsonl -o -name summary.json \))
```

## If something fails
* **"is not the pre-registered item list"**: the environment differs from `requirements.txt`. Send the message; do
  not edit the hash.
* **A merge reports missing items**: rerun the launcher with `SKIP_SMOKE=1 MODELS=<that model>`; it resumes.
* **Only the analysis failed**: `sbatch -A r02230 -p general slurm/occlusion/analyze.sbatch llava15_7b qwen25vl_7b qwen3vl_8b`.
* **Out of disk**: after a model is merged, the `chunks` folders under `results/occlusion/<model>/` can be deleted.
  Do that only for a merged model, and leave that model out of `MODELS` in later reruns, or it is computed again.
