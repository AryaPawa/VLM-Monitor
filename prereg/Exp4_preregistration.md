# Exp 4 pre-registration: one budget-aware monitor, repaired and certified with few labels (plan v2, P4a, P4b, gate G4)

Status: COMMITTED 1 Jan 2027, before Exp 4 was run on real labels.

To commit, change that line to `Status: COMMITTED <date>, before Exp 4 was run on real labels.`
The analysis refuses to run while it says DRAFT; `--check` (files only, no scores) always runs.
Numbers: `prereg/Exp4_thresholds.yaml` (the code reads only that file).

## Goal
Exp 2 showed that an alarm fitted at full budget misses more failures after compression, even with a new threshold. A refit per
operator and budget is the obvious repair, but it needs new labels for every setting. Exp 4 asks two things.
* **P4a, does the repair carry over?** One monitor (M4) is told the budget and the operator and is fitted on 100, 50 and 25% of the tokens. Does it
  keep working at 11%, which it never saw, and for an operator it never saw?
* **P4b, what can be promised with few labels?** With n = 100 to 1,000 labelled questions of the new setting, what upper limit on undetected failures
  can be certified, and does M4 allow a lower limit than the frozen monitor or a monitor fitted on those n labels?

## What had been seen before the commit (written 31 Dec 2026)
* All of Exp 1, G0, G0c, the hidden-object test and the complete Exp 2 for the **output** monitor on all three models.
* From Exp 2: at 11% the refit raises the output monitor's AUROC by only .016 / .027 / .021 (LLaVA, Qwen2.5-VL, Qwen3-VL), at 50 and 25% by
  less than .01. So P4a has little to recover, and the **"nothing to recover" rule below was written knowing this**.
* From Exp 2: at 10% false alarms 15 to 34% of all questions at 11% are undetected failures. No certificate can go below that; the 2 to 10%
  in the plan's power table is out of reach.
* Also seen: wrong refusals are missed by the alarm in 86 to 100% of cases.
* **Not seen**: any score of M4, of the realigned or the pooled monitor, any certificate, any hidden-state monitor on Exp 1 cells outside G0. The code was tested on
  invented data, and on the real records only with made-up labels (moved to random questions, or drawn from an invented rule).

## Data
The Exp 1 cache as in Exp 2: same cells, same file checks, same 20% dev images, same 5 folds. No new inference.
**Target cells**: every operator at 11%. **Source cells**: full budget and every operator at 50 and 25%.

## Monitors
Inputs as in Exp 2: **output** (answer, confidence signals, yes/no log-odds) and **fusion** (the same plus the hidden state).
G0c came back AMBIGUOUS, so the headline monitor is **output**; fusion is reported beside it with its own verdict.

| Name | Fitted on | Plan |
|---|---|---|
| `frozen` | full budget | M1 |
| `realign` | full budget, behind a linear map from the new inputs to the full-budget inputs; no labels | M5 |
| `pooled` | all source cells, not told which cell it reads | ablation |
| `m4_budget` | all source cells, told budget and operator | M4 |
| `m4_operator` | the same, without any cell of the operator it is tested on | M4 |
| `refit` | the target cell itself (thousands of labels) | M6 |

M4 is one logistic model. With b = log2(1 / budget), its log-odds are `w0 + w.x + b (v0 + slope * v.x + u[operator])`: level and weights may drift linearly in b, so
11% is an extrapolation from 100, 50 and 25%. An unseen operator gets the shared drift only.
* Penalties of the plain monitors: Exp 2's rule on dev images, source cells only. Penalty and slope (0 or 1) of M4: dev images, fitted on 100 and 50%, compared on 25%.
* **No label of a target cell reaches any monitor except `refit`.** For fusion, the layer and the penalties of the plain monitor are shared by the held-out-operator runs, so they saw
  dev labels of that operator at 50 and 25%.
* All scores are out of fold: no image is in both training and test, whatever the cell.

## P4a: rules
Within-task AUROC, averaged over the target cells. Gain = monitor - frozen; share = gain of M4 / gain of `refit`. 10,000 bootstrap draws over images, paired; one-sided bounds at 0.05 / 3.
Two tests on the same cells: **new budget** (`m4_budget`) and **new budget and operator** (`m4_operator`). Per model and test, in this order:
* **nothing to recover**: the refit gains less than .01, or its lower bound is not above 0;
* **not recovered**: share below 25%;
* **recovered**: share at least 50%, and the lower bound of (M4 gain - 25% of the refit gain) is above 0;
* **unclear**: anything else.

**P4a SUPPORTED**: both tests "recovered" in at least 2 of 3 models. Only the new budget: **PARTLY SUPPORTED** (does not count for the gate). New budget "not recovered" in at least 2: **REFUTED**.
Otherwise **NOT SUPPORTED**.

## P4b: the certificate
Draw n questions of one target cell at random and label them. The certificate is a threshold T and a number U such that, with probability at least 95% over the draw,
**false alarms are at most 10% and undetected failures (failure and no alarm, share of all questions) are at most U** in that cell.
1. T: Learn-then-Test, fixed sequence from high to low thresholds, exact binomial p-values, risk 2.5%. It uses the first `ceil(0.36 n)` correct answers drawn. A fixed number makes
   T independent of how many failures were drawn, which step 2 needs to be exact. At n = 100 these are 36, the fewest that can certify 10%.
   If no threshold can be certified, T is infinite: never alarm.
2. U: exact binomial (Clopper-Pearson) upper bound from the failures without an alarm among all n, risk 2.5%.
   If too few correct answers were drawn for step 1, U = 100%.

`refit_n` spends half of the n labels on fitting a monitor and certifies with the other half; questions about images it was fitted on neither certify nor count. Its scaler comes from the
unlabelled dev images and its penalty from dev labels of the cell, which is **more help than a real user of n labels has**.
At n = 100 it has too few labels left to certify any alarm; that is a real cost of refitting, and it is why `frozen` is the more telling rival there.

2,000 random draws per cell and n, the same for all monitors (`refit_n`, which needs a new fit each time: the first 500 of them). **Wrong certificate** = the true false-alarm rate or undetected-failure rate in the cell breaks its promise.
Per model, `m4_budget` is
* **not valid** if at n = 100, 200 or 500 more than 5% of its certificates (all target cells together) are wrong;
* **lower** if at each of these n its mean U is below that of `frozen` and of `refit_n`: upper bound of the difference below 0 at 0.05 / 3, standard error from 200 image resamples;
* **not lower** otherwise.

**Telling tasks apart does not count.** There is one threshold for all four tasks, so a monitor can lower U just by knowing which task fails more often, without telling a right from a wrong
answer. This was found in a dry run with shuffled labels: M4 looked up to 3 points better than `frozen` where no monitor can know anything about a single question. The whole test is
therefore repeated with every score replaced by its rank among the unlabelled scores of its own task ("within task"), which gives every task the same share of alarms. If M4 is "lower" with the
plain scores but not within tasks, its verdict is **lower only by telling tasks apart**, and it does not count.

**P4b SUPPORTED**: "lower" (both ways) in at least 2 of 3 models. Otherwise **NOT SUPPORTED**, and the label curve is the result (plan). The size of the difference is always reported; one below
1 percentage point is called practically small in the paper whatever its verdict.

**Gate G4 PASS**: P4a or P4b SUPPORTED. It needs all three models.

## How refusals count
The main analysis counts a wrong refusal ("I cannot tell" on an answerable question) as a failure, as the plan, Exp 1 and Exp 2 do. A user can see a refusal, so it is arguably not
silent. Every table is therefore repeated **without the questions on which the model refused**. This second version never decides the gate.

## Secondary (reported, no decision)
`realign` and `pooled` against `frozen`; the unseen operator at 50 and 25% (Exp 2 found almost nothing to recover there); n = 1,000; certificates of `realign`, `pooled`, `m4_operator` and `refit`; wrong certificates on
the questions that were not drawn and in the worst cell; false alarms and undetected failures when the threshold comes from the source cells and **no** label of the new cell is used (no guarantee).

## Differences from the plan
* The plan does not say when a recovered share is meaningless. The .01 rule does: a share of a gain near zero is noise.
* The held-out operator is tested at 11%, together with the held-out budget, because at 50 and 25% there is almost nothing to recover.
* The within-task version of P4b is not in the plan. It can only make the test harder to pass.
* P4c (smallest safe budget) is optional in the plan and is not built.

## Known limits
* The promise holds for one operator and budget, for questions like those the labels were drawn from. It is an average over the four tasks, not per task, and it does not hold for a new task mix.
* The certificates are tested by drawing from the main questions of the benchmark; the monitors' scores are taken as given.
* The intervals do not include the variation from fitting the monitors again.
* 11% is one step beyond the source budgets. Success there says nothing about, for example, 3%.
