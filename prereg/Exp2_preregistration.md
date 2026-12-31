# Exp 2 pre-registration: why do failure monitors break under compression? (plan v2, P2 and Section 8.1)

Status: COMMITTED 31 Dec 2026, before Exp 2 was run on real scores.

To commit, change that line to `Status: COMMITTED <date>, before Exp 2 was run on real scores.`
The analysis refuses to run while it says DRAFT; `--check` (files only, no scores) always runs.
Numbers: `prereg/Exp2_thresholds.yaml` (the code reads only that file).

## Question
A monitor is fitted at full budget and gets a threshold with 10% false alarms. Then the visual tokens are compressed. Which part
of the damage is a moved **threshold**, a stale **direction**, lost **information**, or a changed **mix** of failure types?
The answer tells an engineer whether to re-threshold, to refit, or to spend more tokens.

## What had been seen before the commit (written 25 Dec, updated 31 Dec 2026)
* All G0 results, and the hidden-object results for LLaVA and Qwen2.5-VL.
* Exp 1 answers and failure counts for LLaVA and Qwen2.5-VL (all cells) and Qwen3-VL (the 12 cells shared with G0).
* An **exploratory, output-only** version of parts of this analysis on LLaVA and Qwen2.5-VL: with the threshold frozen at 10% false
  alarms, false alarms at the 11% budget were 32% / 42% (pooling), 17% / 26% (random), 15% / 23% (DivPrune), 30% (resolution, Qwen2.5-VL) and
  10% / 14% (FastV). The moved threshold looked like the main term and the stale direction looked small. **For the output monitor on
  these two models this is therefore a confirmation with fixed rules, not a blind test.**
* **Added 31 Dec**, after the complete results arrived: the corrected G0 check (AMBIGUOUS), the final hidden-object results, and
  accuracy, failure and abstention rates of all 60 Qwen3-VL cells (labels only).
* **Not seen**: any monitor on Qwen3-VL outside the 12 cells shared with G0, any hidden-state monitor on any Exp 1 cell outside G0, any
  information or mix term. The code was tested on invented labels and hidden states, and on 31 Dec on the real records with the
  labels moved to random other questions (a check that it runs through and finds no gap where none can exist).
* **Changed 31 Dec, before any real score**: one file check. It called a cell "copied" when more than 10% of the first-token probabilities
  equalled those of full budget. Qwen3-VL is so confident that 13 to 17% round to the same number at 50%, so three good cells were
  refused. A cell now counts as copied only when all six confidence signals are equal. No rule, threshold or monitor changed.

## Data
The Exp 1 cache: 4 tasks (9,684 questions), full budget and 12 (LLaVA) or 14 (Qwen) compressed configurations, no new inference.
Every cell must have all its rows and the right model, operator, questions and token count; otherwise nothing runs. A question with an
error in one configuration is dropped from all. The 20% dev images are those of G0.

## Monitors
* **output**: logistic model on the answer, five confidence signals and the signed yes/no log-odds (as in the corrected G0 check).
* **fusion**: the same plus the final-prompt-token hidden state (PCA to 256, own penalty). **probe**: hidden state and task only.
* **M1** is fitted at full budget and frozen (scaler, PCA and weights). **Mc** is the same recipe refitted on configuration c.
  All scores are out of fold: 5 folds, no image in both training and test, same folds for all configurations.
* Layer and penalties: one choice per model and monitor, on the dev images, by the mean AUROC of the refitted monitor over all
  configurations, so that no budget is favoured.

## Measures
FNR = share of failures without an alarm, pooled over tasks. Every task has its own threshold with at most 10% false alarms.
1. **Behaviour or monitor**: pU = P(failure and no alarm); pU_c - pU_1 = (pF_c - pF_1) FNR_1 + pF_c (FNR_c - FNR_1).
2. **Threshold**: M1 on configuration c with its old threshold against a re-set one: change in false alarms and in misses.
3. **Gap** = FNR(M1 on c, re-set threshold) - FNR(M1 at full budget), split by Shapley values over three factors:
   stale direction (is the monitor fitted on the budget it reads?), information (inputs and failures of full budget or of c),
   mix (failure types weighted as at full budget or as at c). The three terms add up to the gap exactly.

**One correction to the plan.** Section 8.1 calls the first factor "M1 or Mc". The gap to explain starts and ends with M1, so in that coding
the terms add up to the gap of the refitted monitor, not of the frozen one. We use the same 8 cells and code the factor
as "fitted on the budget it reads, or on the other one". The terms then add up to the frozen monitor's gap.

Failure types: POPE missed object / invented object; answerability wrong / answered although unanswerable / refused although answerable; GQA wrong; TextVQA
wrong. A type with fewer than 20 failures on one side is merged into the largest type of its task.

## Verdict per model and regime
Regimes: **moderate** = mean over all operators at 50% and 25%; **severe** = mean over all operators at 11%.
10,000 bootstrap draws over images, the same draws everywhere; one-sided bounds at 0.05 / 3 (three models).
* gap >= 3 points and lower bound above 0: **information** if information > direction + mix (bound of the difference above 0),
  **direction + mix** if it is smaller (bound below 0), otherwise **mixed**;
* upper bound of the gap below 3 points: **threshold** if false alarms moved by at least 5 points (bound excludes 0), **no degradation** if the
  move is certainly below 5 points;
* anything else: **unclear**.

The verdict names the main cause of what is left after the threshold is re-set. A threshold can move at the same time; the table says so
in its own column (false alarms moved by at least 5 points, bound excludes 0), and it is reported next to the verdict.

## Decision (per monitor, needs all three models)
* **P2 SUPPORTED**: in at least 2 of 3 models moderate is "threshold" or "direction + mix", and in at least 2 of 3 severe is "information".
  One of the two: **PARTLY SUPPORTED**. Moderate is "information" in at least 2 models: **REFUTED**. Otherwise **NOT SUPPORTED**.
* **Gate G2 PASS**: in both regimes, one and the same of "threshold", "information", "direction + mix" in at least 2 of 3 models, whether or
  not it is the predicted one.
* **Headline monitor**: fusion if the corrected G0 check passes, otherwise output. The others are reported beside it.
  The check came back AMBIGUOUS on 25 Dec, so the headline monitor is **output**.

## Secondary (reported, no decision)
All terms per configuration; misses per failure type; AUROC of the frozen and the refitted monitor; the split when the mix of successes
(true yes / no, refused / answered) is held fixed too.

## Known limits
* "Information" is what this class of monitor can reach at each budget, on that budget's own failures. It can be negative, because
  compression also changes which questions fail. Pure loss of evidence on fixed labels is Exp 3.
* The intervals treat the fitted monitors as given; they do not include the variation from fitting them again.
* Pooling over tasks weights each task by its number of failures.
* A moved threshold can also be repaired only with labels or a model of the shift; that is Exp 4.
