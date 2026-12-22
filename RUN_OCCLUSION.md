# Hidden-object test on IU Quartz

Runs beside Exp 1 and does not touch it: separate clone, separate results folder (`results/occlusion`), lower
queue priority. **Do not run `git pull` in the Exp 1 folder for this**: queued Exp 1 jobs read that checkout.

Needs: the G0 model weights that are already on the cluster, about 4 GPU-hours in total for the three models
(estimated from the G0 and Exp 1 timings), and about 60 GB of free scratch (57 GB results, 2 GB images).

## Before (arya, once)
1. Done: the 100-picture check is in `prereg/occlusion_human_check.csv`.
2. In `prereg/occlusion_preregistration.md`, change `Status: DRAFT` to `Status: COMMITTED <date>, before any
   monitor was scored on these images.` and push it to `main`. The launcher stops with a message until then.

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

The launcher checks that the G0 model weights are in `HF_HOME`, downloads 500 COCO images, makes the covered versions in `$CRA_DATA_DIR/occlusion`, checks that the
question list is the pre-registered one, then submits, per model: 1 smoke job, a merge, 4 full shards, a merge.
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
* **"is not in HF_HOME"**: `HF_HOME` points at another folder than the G0 runs used.
* **GPU out of memory**: the shards keep encoded images on the GPU (up to 32 GB). Put `CRA_ENCODE_CACHE_GB=16` in
  front of the launch command; results stay the same.
* **A merge reports missing items**: rerun the launcher with `SKIP_SMOKE=1 MODELS=<that model>`; it resumes.
* **Only the analysis failed**: `sbatch -A r02230 -p general slurm/occlusion/analyze.sbatch llava15_7b qwen25vl_7b qwen3vl_8b`.
* **Out of disk**: after a model is merged, the `chunks` folders under `results/occlusion/<model>/` can be deleted.
  Do that only for a merged model, and leave that model out of `MODELS` in later reruns, or it is computed again.
