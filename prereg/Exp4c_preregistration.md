# Exp 4c pre-registration: the smallest token budget that can be certified (plan v2.1, A.3, P4c)

Status: COMMITTED 1 Jan 2027, before P4c was run on real labels.

Numbers: `prereg/Exp4c_thresholds.yaml`. The certificate is the one of P4b (`prereg/Exp4_preregistration.md`, `prereg/Exp4_thresholds.yaml`), unchanged.
**P4c is optional in the plan, decides no gate and has no "supported" verdict.** It turns the certificates into the number an engineer wants: how far can I compress?

## Question
An engineer fixes a promise a: "at most a share a of all questions gets a wrong answer without an alarm, and at most 10% of the correct answers raise a false alarm". They know the right
answer to n questions and may ask the model those questions at every budget. What is the smallest budget for which they can make the promise, and does the alarm let them go lower
than having no alarm?

## What had been seen before (1 Jan 2027)
All of Exp 1, Exp 2 and Exp 4 for the output monitor, which includes the certified limits at 11% and the undetected failures of the frozen alarm at every budget. So the outcome
can be guessed and this is **not a blind test**. Not seen: any certificate at 100, 50 or 25%, and any certified budget. The code was tested on invented data only.
Expected: the alarm allows clearly smaller budgets than no alarm; `m4_budget` and `frozen` differ little; LLaVA-1.5 can keep no promise below about 20% even at full budget.

## Data
The out-of-fold scores saved by Exp 4 (`exp4_<model>_output_scores.npz`), main questions only. One ladder per operator, from large to small: 100, 50, 25, 11% (resolution: 100, 25, 11%).
The plan also lists 75%; Exp 1 has no cell there. The same n questions are used at all budgets.

## Method
At budget b, the P4b certificate from the n questions gives a threshold T and a limit U with P(false alarms <= 10% and undetected failures <= U) >= 95%.

1. **Sequence (plan, headline).** Go down the ladder and certify budget b while U <= a; stop at the first budget where this fails. The smallest certified budget is the answer.
   *What is guaranteed.* Call b **unsafe** if no threshold on this score keeps false alarms at 10% and undetected failures at a. If b is unsafe, U <= a can only happen when the certificate is wrong, so with probability <= 5%.
   An unsafe budget can only be certified if the first unsafe one on the ladder is, hence P(any unsafe budget is certified) <= 5%, whatever the dependence between budgets and without assuming that risk grows as
   the budget shrinks.
   *What is not.* The sentence is about the budget, not about the threshold T that is then used. At a safe budget T itself can still be unlucky; the proof bounds that only by 5% per budget.
2. **All at once (stricter, secondary).** Both risks are divided by the number of budgets on the ladder. Then all certificates hold together with 95%, so the promise covers the budget **and** the threshold that is deployed,
   any promise a may be chosen afterwards, and budgets may be skipped. The price is a wider limit.

**No alarm**: the exact 95% upper limit of the plain failure rate takes the place of U (its whole risk of 5% goes into that one limit).

## Reported
For each model, n, promise and alarm, averaged over the operators and 2,000 label draws:
* the share of draws that end at each budget, or at none (not even the full budget can be promised);
* **steps**: 0 = nothing certified, 1 = full budget, and one more for each smaller budget. Mean over operators, draws and the seven promises, so that no single promise is picked;
* differences in steps `frozen - none` and `m4_budget - frozen`, with intervals from 200 image resamples (one-sided level 0.05 / 3 for the words below);
* the **true** smallest safe budget: the same walk with the true rates of the questions in place of the limits.

Words used in the paper, for n = 500: an alarm "allows smaller budgets" than another if the lower bound of the difference in steps is above 0. Below 0.1 steps it is called practically small.

**Validity check** (must hold, otherwise the code is wrong): in every ladder, promise and n, at most 5% of the draws certify an unsafe budget (sequence), and at most 5% end at a budget whose threshold breaks the promise
(all at once); three Monte Carlo standard errors are allowed. The second number is also reported for the sequence, where it is not proven.

## Refusals
Main version: a wrong refusal is a failure, as everywhere. Secondary version: a user can see a refusal, so it is never an undetected failure. All questions stay in, and false alarms are still counted among correct answers.

## Known limits
* `m4_budget` and `refit` were fitted on thousands of labels of the 50 and 25% cells (`refit`: of every cell). Only `frozen` needs nothing but the n labels. They show what a better alarm would buy.
* The promise is about questions like the n labelled ones and about the average over our four benchmarks. A new task mix needs new labels.
* If answers are judged by hand, n questions mean up to n judgements per budget.
