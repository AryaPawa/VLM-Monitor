# VLM-Monitor: CRA paper 1, Phase 1 (first experiment: Exp 0 + G0)

This repository runs the **first gate of the CRA paper-1 plan (v2.1)**. It answers one question
before any further compute is spent:

> Does a hidden-state failure monitor carry information that the model's own output confidence
> does not, at full budget (**P0a**), and on items whose evidence was removed by 11% visual-token
> compression (**P0b**)?

The answer is a pre-registered GO / AMBIGUOUS / NO-GO decision written to
`results/g0/analysis/G0_decision.md`. That decision chooses the next experiments (plan v2.1, Section 11).
A secondary, pre-registered test (**P3e**, new in v2.1) checks whether an *erasure-aware*
monitor, which also looks at what the compressor threw away, beats the plain monitor.

Everything runs from a blank conda environment: datasets and models are downloaded by scripts,
GPU work is resumable, and one node with **3 H100s** is enough (about 1 to 2 hours of wall time for the checks,
then an estimated 1 hour or less per model).

> **Next steps on IU Quartz (from 22 Dec 2026): one command.** The G0 cache is merged for all three
> models and the pre-registration is committed. On the login node, in the repository root:
>
> ```bash
> git pull
> ACCOUNT=r02230 GPU_PART=h100-single CPU_PART=general bash slurm/single_gpu/next_steps.sh
> ```
>
> It submits the G0 analysis (CPU partition, about 1 to 4 hours) and the whole Exp 1 chain (roughly 7 to
> 10 GPU-hours in 1-GPU jobs; see Section 6b), and prints the `tar` command for the small files to send back.
> Details: [`RUN_NEXT.md`](RUN_NEXT.md). Laptop (Windows) checks: Section 7.
>
> **Corrected G0 check (25 Dec 2026).** G0 passed through P0b, but there the output-only monitor was never told the
> answer and every question had the true answer "yes", so P0b must not be cited as evidence for the hidden state.
> `cra.analysis.g0_corrected` repeats the test with both flaws removed (CPU only, no new inference): [`RUN_G0C.md`](RUN_G0C.md).
>
> **Exp 2, why monitors break under compression (25 Dec 2026).** `cra.exp2.analyze` splits the loss of a frozen monitor into threshold,
> stale direction, information and failure mix, from the Exp 1 cache (CPU only): [`RUN_EXP2.md`](RUN_EXP2.md).
>
> **Exp 4, a budget-aware monitor and its certificate (31 Dec 2026).** `cra.exp4.analyze` tests whether one monitor that is told the budget carries over to
> unseen settings, and what n = 100 to 1,000 labels can certify (CPU only, same cache): [`RUN_EXP4.md`](RUN_EXP4.md).
>
> **Fair comparison, does the hidden state help? (rules locked 1 Jan 2027, not run yet).** `cra.fair.compare` compares the alarms of Exp 2 and Exp 4 with and without the
> hidden state on the same questions, once more with the question visible to both sides (CPU only, needs the hidden states): [`RUN_FAIR.md`](RUN_FAIR.md).
> Each model gets its own verdict. How the earlier experiments are reported model by model: [`prereg/PER_MODEL_2027-01-01.md`](prereg/PER_MODEL_2027-01-01.md).
>
> **Exp 3, does the hidden state notice that the evidence is gone? (rules locked 1 Jan 2027, not run yet).** `cra.exp3.analyze` compares missed with absent objects by the share of
> the object's tokens kept, and unlucky with lucky draws of random pruning (CPU only, needs the hidden states): [`RUN_EXP3.md`](RUN_EXP3.md).

---

## 0. What you need

* A Linux cluster with SLURM, one node with 3 GPUs (H100 80 GB; A100 80 GB also works), and
  conda (Miniforge or Anaconda) on the login node.
* Internet on the login node (downloads). Compute nodes can be offline.
* About 60 GB of disk for weights (`hf_cache/`), 25 GB for data (`data/`), and 40 GB for
  the G0 results. Exp 1 adds about 140 GB (hidden states of 43 model-configurations, as chunks and merged).
* No Hugging Face token is needed (all three models and all datasets are public).

## 1. Setup (login node, about 10 minutes)

```bash
git clone https://github.com/AryaPawa/VLM-Monitor.git
cd VLM-Monitor
# if conda is a module on your cluster:  export CRA_MODULES="anaconda3"   (any module names)
bash scripts/setup_env.sh          # creates env "cra" (Python 3.12, pinned stack) and runs the CPU tests
```

`setup_env.sh` ends by running the CPU test suite (about 5 minutes, see Section 7). It must print
`OK: environment 'cra' is ready`.

Optional: to put the large folders somewhere else (for example scratch), export these before *every*
command, or add them to your `~/.bashrc`:

```bash
export CRA_DATA_DIR=/scratch/$USER/cra/data
export CRA_RESULTS_DIR=/scratch/$USER/cra/results
export HF_HOME=/scratch/$USER/hf_cache
```

## 2. Download data and models (login node, about 30 to 60 minutes)

```bash
bash scripts/download_data.sh
```

This builds three task manifests under `data/manifests/`:

| Task | Source | Items | Notes |
|---|---|---|---|
| `pope_adv` | POPE adversarial (GitHub) with RePOPE corrected labels (GitHub) + COCO val2014 images and instance masks | 2,684 | mask PNGs for every "yes" item (needed for P0b) |
| `gqa` | `lmms-lab/GQA` testdev-balanced (Hugging Face) | 3,000 | sampled with seed 20261214 |
| `answerability` | `sungguk/visual-answerability` CLEVR + PlotQA configs (Hugging Face, CC BY 4.0) | about 2,000 | whole groups kept together |

It then downloads the three models and records the exact commit of each one in
`data/models_lock.json`, so every later job loads the same weights offline:
LLaVA-1.5-7B (`llava-hf/llava-1.5-7b-hf`), Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct.

The script is **idempotent**: finished steps leave a marker in `data/markers/` and are skipped.
If the network fails, run it again. `data/download_report.json` lists counts and any skipped items.

## 3. Run everything (one command)

```bash
bash slurm/submit_phase1_first.sh -p <gpu_partition> -A <account>
```

Any sbatch flag you add (partition, account, `--qos`, `--constraint=h100`) is passed to every job.
This submits one dependency chain:

| Job | What it does | GPUs | Time limit |
|---|---|---|---|
| `exp0_verify` | **Identity gate.** Our inference path (needed to compress tokens and read hidden states) must reproduce the stock Hugging Face model on real data: top-1 agreement ≥ 0.98, answer agreement ≥ 0.97, FastV keep-all equals no compression. Fails the chain if not. | 3 (one model each) | 1 h |
| `exp0_smoke` | First 200 items of each G0 cell for all 3 models. Writes `results/exp0_smoke/analysis/exp0_accuracy.md` (accuracy with Wilson CIs vs published numbers). | 3 | 2 h |
| `g0_cache` x 3 | All G0 cells for one model: 3 workers, one per GPU, each taking a fixed hash-based share of items. Then merge. | 3 | 8 h each |
| `g0_analysis` | CPU only: probes, 5-fold image-disjoint cross-fitting, 10,000-draw paired cluster bootstrap, Holm over models, pre-registered decision. | 0 | 4 h |

Watch progress with `squeue -u $USER` and `tail -f logs/*.log`. Every log line is JSON; the
`chunk_committed` lines show items done and an ETA per cell.

You can also run the steps one at a time:

```bash
sbatch -p <part> -A <acct> slurm/exp0_verify.sbatch
sbatch -p <part> -A <acct> slurm/exp0_smoke.sbatch
sbatch -p <part> -A <acct> slurm/g0_cache.sbatch llava15_7b     # and qwen25vl_7b, qwen3vl_8b
sbatch -p <part> -A <acct> slurm/g0_analysis.sbatch
```

**Clusters that allow one GPU per job** (e.g. IU Quartz `h100-single`): use the single-GPU chain,
which runs each model as `NS` independent 1-GPU shard jobs plus a CPU merge:

```bash
GPU_FLAGS="-A <acct> -p <gpu_partition> --gres=gpu:1" CPU_FLAGS="-A <acct> -p <cpu_partition>" \
  NS=4 MODELS="llava15_7b qwen25vl_7b qwen3vl_8b" bash slurm/single_gpu/launch.sh
```

`SKIP_VERIFY=1` / `SKIP_SMOKE=1` skip stages a model already passed. The analysis job needs all
three models merged: when `MODELS` is a subset, pass the other models' pending merge job ids as
`DEP_EXTRA=":<id>:<id>"`, or set `SKIP_ANALYSIS=1` and submit `slurm/g0_analysis.sbatch` once every
model is merged. If a merge reports missing
items, its log line `missing_by_shard` names the shard job(s) to resubmit. Before committing the
pre-registration, `python -m cra.analysis.g0_power --models <models>` counts the failures each G0
rule needs (labels only, no monitor scores).

**Compute.** About 37,000 generations per model (7,700 items at full budget, 23,000 compressed, and
self-consistency + P(True) on a fixed 1,000-item subset), at batch size 1 with a KV cache; the 5
self-consistency samples share one prefill. Answers are 1 to 10 tokens, so the prefill dominates.
We estimate under 10 GPU-hours for all three models, inside the plan's 30 GPU-hours for Exp 0 + 0b. The `chunk_committed` log lines give the real ETA within the first hour.

## 4. Resume, restart, failures

* Results are written in **chunks** (32 items) with an atomic commit: `arrays.npz` is written first and
  `records.jsonl` last. A chunk exists only if its `.jsonl` exists. A killed job loses at most the
  chunk in progress.
* **To resume, resubmit the same command.** Finished items are skipped. Item ownership is a stable hash
  of the item id, so you can even resume with a different number of GPUs.
* `g0_cache` asks SLURM for a signal 5 minutes before its time limit, stops cleanly and requeues itself
  (`--requeue`). If your cluster forbids requeue, the log says so; resubmit by hand.
* A per-item error (for example, a corrupt image) is recorded and the run goes on. If more than 2% of
  items fail after 50 items, the worker stops on purpose, because that signals a bug, not bad luck.
* Out of memory is never swallowed. It is not expected: 7 to 8B models in bf16 use about 20 GB.

## 5. Outputs

```
results/
  exp0_identity/<model>.json            identity gate report (PASS/FAIL, agreement, max logit diff, token counts, prefill ms)
  exp0_smoke/...                        200-item smoke cells + analysis/exp0_accuracy.md
  g0/<model>/<task>__<operator>__b<budget*1000>/
      chunks/                            raw resumable chunks
      merged/records.jsonl               one row per item: answer, correctness, failure type, confidence features,
                                         object-kept fraction, token counts, timings, self-consistency, P(True)
      merged/arrays.npz                  hidden states (4 layers: last prompt token, first answer token, visual mean),
                                         last-row attention over visual tokens, residuals, object coverage, kept ids
      merged/summary.json                counts, accuracy, missing/duplicate checks
  g0/analysis/<model>/g0_<model>.json   all G0 statistics for one model (+ bootstrap draws .npz)
  g0/analysis/G0_decision.md            THE DECISION (also .json)
  g0/analysis/exp0_accuracy.md          full-run accuracy vs published numbers
```

## 6. What G0 decides (pre-registered: `prereg/`)

The thresholds live in `prereg/G0_thresholds.yaml`, which is the only file the analysis reads.
`prereg/G0_preregistration.md` explains them in prose. Both were committed on 22 Dec 2026 (commit
`68068a7`), before any monitor or confidence baseline was scored; `next_steps.sh` refuses to start the
analysis if `prereg/` is not marked committed or has local edits.

* **P0a GO**: in at least 2 of 3 models, the monitor beats the best output-confidence baseline with Holm
  one-sided p < 0.05, ΔAUROC ≥ +0.03 and TPR at 10% FPR at least 5 points higher. **NO-GO** if the upper 95%
  bound of ΔAUROC is below +0.02 in at least 2 models. **AMBIGUOUS** if only the fusion monitor passes.
* **P0b**: at 11% budget, on removed-evidence items (≤ 25% of the queried object's tokens survive),
  at least 300 failures and ΔAUROC ≥ +0.05.
* **What the fusion monitor must beat** is set by `fusion_comparator`: `BEST_OUTPUT` (the single best
  output signal, as in plan v2) or `M1f_output_fusion` (the same logistic model on the output features
  alone, which isolates the hidden state's contribution). The committed choice (20 Dec 2026) is
  `M1f_output_fusion`. Both differences are always reported in `G0_decision.md`.
* **P3e (secondary)**: does adding discarded-evidence-mass features (M2e) beat fusion by ≥ +0.02 (Holm)?
* Each model needs at least 900 failures in total; a model below that is flagged as underpowered.

## 6b. Exp 1: the compression frontier cache (`configs/exp1.yaml`)

Exp 1 caches every configuration that Exps 2 to 4 analyse on CPU. Per model and task there are 15
configurations: random, pooling, DivPrune and FastV at 50 / 25 / 11% of the visual tokens, two lower
input resolutions (25% and 11% of the image area), and the full budget. The tasks are POPE-adversarial,
GQA, the answerability set, and TextVQA (validation, 2,000 questions, VQA accuracy ≥ 0.5 counts as correct).

* **Resolution runs on the Qwen models only.** LLaVA-1.5 resizes every image to 336 px, so a smaller input
  still gives 576 tokens: it loses detail but saves nothing, so it is not a compression setting there.
  LLaVA therefore has 13 configurations per task.
* **G0 cells are reused, not recomputed.** The 12 G0 cells (full budget, and pooling, FastV and random at 11%,
  on POPE, GQA and answerability) are computed identically in Exp 1. `python -m cra.runner.reuse_cells --src
  configs/g0.yaml --dst configs/exp1.yaml --model M` copies their committed chunks, using hard links. It
  refuses any cell whose prompt, decoding, captured layers, FastV layer or seed differ.
* **New record fields**: `silent_failure` (a failure the model did not announce; an "unanswerable" answer
  is visible, so undetected-failure metrics count only silent failures), `obj_tokens_left` (object tokens
  that survive compression: the G0 labels showed the miss rate follows this count, not the kept fraction)
  and `soft_acc` (TextVQA's VQA accuracy). Reused G0 records get the same fields.

```bash
python -m cra.data.download --only textvqa          # login node, once (~1 GB of parquet shards)
GPU_FLAGS="-A r02230 -p h100-single --gres=gpu:1" CPU_FLAGS="-A r02230 -p general" \
  bash slurm/single_gpu/launch_exp1.sh               # per model: reuse -> smoke shards -> smoke merge -> shards -> merge
```

The chain writes `results/exp1/<model>/<cell>/merged/`, `results/exp1/analysis/exp0_accuracy.md` and
`results/exp1/analysis/exp1_frontier.{md,csv}`. Rerunning it resumes every stage.

* **Compute.** New generations per model: about 115,000 for the Qwen models and 95,000 for LLaVA (the 12 G0
  cells are copied). The G0 logs show 0.06 s per compressed item for LLaVA, and the recorded times suggest about
  0.1 s for the Qwen models: roughly 1.5 to 3.5 GPU-hours per model, or 0.5 to 1 hour per shard with 4 shards,
  plus queue time (an extrapolation; `chunk_committed` log lines give the real ETA).
* **Encoding is shared across cells.** Each shard encodes an image once per task and reuses it in every cell
  except `resolution`. Outputs are bit-identical with and without this. `CRA_ENCODE_CACHE_GB` sets the GPU
  memory it may use (default 16; 0 turns it off).
* **Broken cells stop the chain.** A merge fails if more than 2% of a cell's items raised an error, so a cell
  that is broken in the smoke stage no longer reaches the full run.
* **Frontier tables** (`python -m cra.analysis.exp1_frontier --exp configs/exp1.yaml`): accuracy with a 95%
  interval, the visual-token fraction actually seen, abstentions, silent failures, compression-caused
  failures (correct at full budget, wrong here), POPE yes/no accuracy and median timings, per model, task and
  configuration. It reads only `records.jsonl`, so it also runs on a laptop from the files sent back. For
  `resolution` the token fraction comes from the full-budget cell of the same image (the record's own
  `n_vis_full` counts the already reduced image).
* **Timings.** `encode_ms` (vision encoder), `op_ms` (the operator itself, e.g. DivPrune's greedy selection;
  new in Exp 1) and `prefill_ms` (LLM prefill, which includes FastV's in-model pruning) are recorded per item.
  The cache jobs share nodes, so these are indicative; latency claims need a dedicated timing run.

## 7. Tests (CPU, no downloads)

```bash
conda activate cra
python -m pytest -q tests          # about 5 minutes
bash scripts/smoke_test_cpu.sh     # whole pipeline with tiny models, about 3 minutes
```

**On Windows (PowerShell, e.g. the VS Code terminal)**, no conda needed. Python 3.12 from python.org:

```powershell
cd "<folder of your VLM-Monitor clone>"
git pull
py -3.12 -m venv .venv
# if activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt                 # torch from PyPI is the CPU build on Windows (fine for tests)
pip install -e . --no-deps
$env:PYTHONUTF8 = "1"
python -m pytest -q tests                       # includes the whole tiny-model pipeline (run, kill, resume, merge)
```

`scripts/smoke_test_cpu.sh` is bash; on Windows the pipeline tests in `tests/test_pipeline.py` cover the
same steps. The G0 analysis itself needs the hidden-state arrays (about 18 GB for the three models) and
16 CPUs for up to 4 hours, so it runs on the cluster's CPU partition. The Exp 1 frontier tables need only
the records, so after copying `results/exp1/` back (records only) you can run them on the laptop:

```powershell
python -m cra.analysis.exp1_frontier --exp configs/exp1.yaml --results-dir C:\path\to\results\exp1
```

The tests build tiny, randomly initialised models from the **same Hugging Face classes** as LLaVA-1.5,
Qwen2.5-VL and Qwen3-VL (including DeepStack and M-RoPE), so the real code paths run on CPU. They check:

* our forward pass equals the stock model's logits (all three families), and greedy generation gives
  the same text as `model.generate`; the KV-cached decode equals re-running the full sequence
  (identity, FastV, pooling, random), and shared-prefill sampling equals separate calls;
* captured attention equals eager attention probabilities; FastV with all tokens kept equals no
  compression; FastV's kept set is the top-k of layer K-1 attention and stays fixed while decoding;
* every operator (random, pool, DivPrune, FastV) runs and respects its budget;
* object masks map onto the right visual tokens through the real CLIP and Qwen image processors,
  including LLaVA's pad-to-square;
* metrics, bootstrap (one weight per image across operators), cross-fitting, the crash-safe store,
  answer scoring; the fusion monitor keeps low-dimensional features that PCA would discard;
* no source file is hidden by `.gitignore` (the bug that dropped `cra/data/` from the first push);
* runner → simulated kill → resume with a different shard count → merge: every item exactly once;
* the analysis + gate on synthetic results: a planted hidden-state signal gives GO (or AMBIGUOUS at
  small n), and no signal gives NO-GO.

## 8. Verified vs not yet verified

| Verified on the cluster (IU Quartz, H100, 15 to 20 Dec 2026) | Verified on CPU (this repository) | Not verified yet |
|---|---|---|
| Downloads and manifests (POPE-adv/RePOPE 2,684, GQA 3,000, answerability 2,000 items) | Exactness vs stock HF for all 3 model families (tiny models) | The G0 analysis on real results |
| Identity gate PASS for all three models (prefill logits identical, answers 100%; Qwen2.5-VL after PR 2) | Attention capture, FastV, operators, token-grid mapping with real processor configs | TextVQA download (`lmms-lab/textvqa` parquet schema) |
| Full G0 cache + merge for all three models (36 cells, 0 errors, 0 missing); about 20 min per 1-GPU shard | Resume, concurrent shards, merge, analysis, gate logic, reuse of G0 cells in Exp 1, frontier tables | Exp 1 on real models (DivPrune, resolution and TextVQA run on CPU tiny models only) |
| | | The test suite on Windows (file encodings and fsync were made Windows-safe on 22 Dec, but not run there) |

## 9. Troubleshooting

* **`conda not found`**: set `export CRA_MODULES="<your conda module>"`, or install Miniforge in your home.
* **Older NVIDIA driver** (`python scripts/check_gpu.py` fails inside a job):
  `pip install --force-reinstall torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu126`
* **glibc older than 2.28** (very old OS, wheels refuse to install): use a newer login/compute image or a container.
* **Compute nodes cannot see `hf_cache/`**: put `HF_HOME` on a shared filesystem (Section 1) and re-run `download_data.sh`.
* **Identity gate FAILs for one model**: first check that the mismatches are not decoding settings: the
  report's `checkpoint_generation_config_ignored` lists what the checkpoint would add (Qwen2.5-VL ships
  `repetition_penalty: 1.05`); both our path and the reference are plain greedy. Otherwise the chain stops. Send `results/exp0_identity/<model>.json` and the log. The plan's fallback is Qwen2.5-VL-3B (`qwen25vl_3b` in `configs/models.yaml`).
* **A cell is incomplete at merge**: resubmit `g0_cache.sbatch <model>`; it only runs the missing items.
  With the single-GPU chain, resubmit the shard(s) named in the merge log's `missing_by_shard`.

## 10. Layout

```
configs/        paths, models (HF ids, pixel budgets), experiments (g0, exp0_smoke), reference accuracies
prereg/         thresholds (machine-readable) + pre-registration text: G0, corrected G0 check (G0c), Exp 2, Exp 3, Exp 4, fair comparison, hidden-object test
cra/data/       downloads, manifests, prompts, answer scoring
cra/models/     inference adapter (exact stock forward + compression + capture), operators, attention capture, token grid
cra/runner/     resumable sharded runner, merge, identity gate, accuracy report
cra/exp2/       Exp 2: checked loading of the Exp 1 cache, frozen and refitted monitors, decomposition, verdicts
cra/exp3/       Exp 3: missed or absent object by share of its tokens kept, unlucky or lucky random draws (P3, gate G3)
cra/exp4/       Exp 4: budget-aware monitor and its rivals, transfer test (P4a), certificates from few labels (P4b), gate G4; smallest certified budget (P4c, ladder.py)
cra/fair/       alarms with and without the hidden state on equal terms, and the control that sees the question (question.py)
cra/analysis/   metrics, cluster bootstrap, cross-fitting, monitors, DEM features, G0 analysis, gate
slurm/          sbatch files (1 node x 3 GPUs) + one-shot submit script; single_gpu/ for 1-GPU-per-job clusters
scripts/        env setup, downloads, GPU check, CPU smoke test
tests/          tiny models, synthetic data, unit + end-to-end tests
```
