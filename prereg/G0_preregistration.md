# G0 pre-registration (Exp 0b; plan v2 Sections 7, 10, 11; v2.1 addendum)

Status: COMMITTED 22 Dec 2026, before any monitor or confidence baseline was scored.
The plan's target was 17 Dec. The GPU caches for all three models were finished on 20 Dec. Between
then and this commit we read answers, labels and token-grid metadata only, never a confidence score,
P(True), self-consistency output or hidden state. From those we computed:
- accuracy per cell, and POPE accuracy split by gold answer (yes / no);
- the answerability failure mix (wrong / unsupported / abstained) and abstention rates;
- which compressed-budget failures were also failures at full budget;
- on POPE "yes" items, the miss rate by the queried object's kept fraction and by the number of
  object tokens left, and the object's area, per operator;
- the power check (`python -m cra.analysis.g0_power`): main-split failures at full budget 2,345
  (LLaVA-1.5-7B), 1,813 (Qwen2.5-VL-7B), 1,580 (Qwen3-VL-8B), against a floor of 900; pooled
  removed-evidence failures 810, 649 and 538, against a floor of 300. Every model is powered.
One rule changed after some of these were seen. On 20 Dec 2026 we added an output-only fusion
control (M1f_output_fusion) and made it the comparator the fusion monitor must beat (commits
9385345 and e05ca68). By then the Qwen3-VL accuracy and failure counts on the full G0 cache, and
200-item smoke accuracies for LLaVA-1.5-7B and Qwen3-VL, had been read; no monitor or confidence
baseline had been scored. No other threshold, rule or item definition changed.
Machine-readable thresholds: `prereg/G0_thresholds.yaml` (the analysis code reads only that file).

## Question
* P0a. At full budget, does the hidden state (probe M2, or fusion M2f = probe + output
  features) add failure-detection information beyond the strongest cheap output signal?
* P0b. At the 11% budget, on POPE items whose queried object lost most of its tokens, does the
  hidden state flag failures that output confidence misses?
* P3e (v2.1, secondary). Does an erasure-aware monitor (M2e = M2f + discarded-evidence-mass
  features) beat M2f on the same removed-evidence items?

## Data and models
LLaVA-1.5-7B, Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct (fallback Qwen2.5-VL-3B if the Exp 0
identity check fails). POPE-adversarial with RePOPE labels (2,684 items after RePOPE removes
ambiguous ones); GQA testdev-balanced, 3,000 questions sampled with seed 20261214; Cha et al.
visual-answerability, CLEVR and PlotQA configs, ~1,000 rows each, whole groups sampled.
Preprocessing: each model's own processor at its default resolution (Qwen min/max pixels in
configs/models.yaml); LLaVA-1.5 pads to square with the mean colour first, as in its own eval.

## Failure labels (fixed before any monitor exists)
POPE: first yes/no word vs RePOPE label. GQA: normalised exact match. Answerability: relaxed
match (5% numeric tolerance); answering an unanswerable item = F_unsup; "unanswerable" on an
answerable item = F_abst. Only the answerability prompt offers the "unanswerable" option.

## Monitors and features
Final-prompt-token hidden state at layers {L/2, 5L/8, 3L/4, L}. Probe = standardise -> PCA(256)
-> L2 logistic regression; layer and C chosen on the dev split only. PCA acts on the hidden-state
columns only: in the fusion (M2f) and erasure-aware (M2e) monitors the output, task and DEM
features are standardised and enter the logistic regression unreduced. Output baselines: first
token prob, min answer-token prob, mean token log-prob, first-token entropy, yes/no margin
(POPE); the best per task is chosen on the dev split. Output-only fusion (M1f): the same
logistic model on all output features + task, without the hidden state. Its difference to
M2f is what the hidden state adds; M2f minus the best single output signal also credits the
combination of several confidence features. `fusion_comparator` in the thresholds file says
which of the two the decision rule uses; both are always reported. Chosen 20 Dec 2026, before any
monitor was scored: M1f (fusion must beat output-only fusion, so a pass means the hidden state adds
information). M1b (secondary): K=5 self-consistency
(T=0.7, top-p 0.95) and P(True) on a fixed 1,000-item subset. Artifact baseline: task, answer
polarity, answer and prompt lengths, token count.

## Protocol
20% of image clusters form the dev split (seeded hash). The rest is scored with 5-fold
image-disjoint cross-fitting (StratifiedGroupKFold by task x failure). AUROC is stratified by
task (pairs within a task only). Inference: paired image-cluster bootstrap (10,000 resamples,
clusters resampled within each task), one-sided p = share of resampled deltas <= 0, Holm
over the 3 models. DeLong per task is reported as a check only.

## Decision rule
* P0a GO: in >= 2 of 3 models, Holm p < 0.05, point dAUROC >= +0.03 and TPR@10%FPR gain >= +5 pp
  (probe vs the best output signal; fusion vs output-only fusion, per `fusion_comparator`).
  "Probe" passes -> GO; only "fusion" passes -> AMBIGUOUS (fusion becomes the primary monitor).
* P0a NO-GO: one-sided upper 95% bound < +0.02 in >= 2 models -> switch to framing F1.
* P0b GO: in >= 2 of 3 models, >= 300 removed-evidence failures, Holm p < 0.05, point >= +0.05.
* G0 passes if P0a or P0b is GO.

## Removed-evidence items (P0b)
POPE items with label "yes" and a COCO mask of the queried category. The mask is mapped onto
each model's token grid through the model's own image processor. Kept fraction:
selection operators (random, FastV) = coverage-weighted share of the object on kept tokens;
pooling = share of the object lying in pooled cells it covers >= 50% (not diluted below one
token). Removed evidence = kept fraction <= 0.25. Items are pooled over the three 11%
operators; AUROC is stratified by operator. In the bootstrap an image keeps ONE weight across
the three operators (clusters are resampled within task), because the same image and question
appear under every operator. Random dropping is added to the plan's pooling and
FastV because it is the operator that actually removes evidence uniformly (the null); this is
declared here, before scoring.

## Stop rule
Each null may add at most one pre-registered follow-up analysis. No new pipelines to rescue a hypothesis.
