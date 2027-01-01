# Experiment 3: does the hidden state notice that the evidence is gone? (P3, gate G3)

Status: DRAFT (to be committed by arya; until then no alarm of this experiment can be fitted)

Numbers: `prereg/Exp3_thresholds.yaml`. Code: `cra/exp3/`. Plan: paper plan v2.1, hypothesis P3, experiment 3, appendix A.1.

## Question
Compression throws image tokens away. Sometimes the tokens of the very object we ask about are among them. The model then often says "no", as if the object were not there. **Does the hidden state
carry a sign that evidence is missing, when the answer and the confidence do not show it?** How does this depend on the share of the object's tokens that was kept?

## Data
POPE questions of Exp 1 (2,684 per configuration, 500 images). The share kept comes from COCO masks on the token grid of each model (1,129 of the 1,187 present objects have a mask). Operators random, DivPrune, FastV
and pooling at 50, 25 and 11%. Nothing new is run on a GPU. Resolution scaling is left out: it drops no token, so "share kept" has no meaning there.

The plan compares the **failure** AUROC inside each bin of the share kept. Taken literally this is empty: a share exists only for present objects, and for a present object every failure is a "no" and every "no" is a failure. The
answer alone would give AUROC 1. The two tests below ask the same question with the answer held fixed.

## Both tests: equal inputs
Two alarms per tier. They differ only in the hidden state (last prompt token, four layers).
* tier **output**: the answer and all confidence signals;
* tier **visible**: the same and the question (object asked about, first word, lengths, image size).

Fitting is the code of G0c, unchanged: each side may be linear or boosted trees, dev images (20%) choose everything, the other images are scored out of fold. One alarm per model for all budgets and operators.

## Test 1: missed or absent?
Only questions answered **"no"**. y = 1: the object is there and **1-75%** of its tokens were kept (the plan's bins). y = 0: there is no such object. AUROC within each configuration.
"Not seen before" = the same without random, FastV and pooling at 11%, which G0c part B used.

**Limit (the plan's 0% bin).** The same with nothing of the object left, for random and DivPrune. FastV and pooling are not used here: FastV drops tokens inside the language model, after two layers have read them, and pooling only dilutes
them. The plan expected AUROC near 0.5. G0c already shows that this cannot hold as written, because the question alone tells a lot (some objects are present more often). The limit is therefore: **no gain beyond the question**.

## Test 2: an unlucky or a lucky draw? (new, not in the plan)
In test 1 present and absent objects also differ in other ways (the scene, the object), and small objects lose everything more often than large ones. Random pruning gives a clean experiment inside our data: **which tokens are dropped is a
coin toss**, and it keeps the budget's share of every object on average.
* y = 1 **unlucky**: at most half of the budget's share of the object was kept (at 11%: at most 5.5% of it). y = 0 **lucky**: at least the budget's share. In between: left out.
* The chance of bad luck depends only on the size and the shape of the object. It is computed for each question by 2,000 simulated draws on its mask. Questions whose outcome was almost certain (below 2% or above 98%) are left out.
* AUROC only between questions with the same budget, the same answer and a similar chance (five groups). Both sides also get the exact chance as an input.
* Then nothing that existed before the draw can predict it: not the scene, not the object, not the question.
* One subtlety. Once the **answer** is known, the past does tell something: a clearly visible object that is now answered "no" was probably unlucky. So a gain can have two sources: a trace of the loss itself, or a memory of how visible the
  object should have been. Both are signs that evidence is missing which the confidence lacks, so both count for P3. To tell them apart, the same alarm is also fitted with the hidden state **before** pruning in place of the one after it.
  If test 2 is "yes" and "after" beats "before" by at least 0.05 with a lower bound above 0 in both tiers, the verdict **trace of the loss itself** is "yes", and only then may the paper say so. This is strict on purpose: the
  alarm with the state before pruning knows what the model would have said with all tokens, and it gets the better of two tunings. It does not change P3.

Two checks come with it. The kept share is recomputed from the mask and the seed of every draw and must agree with the record (else the run stops). And the hidden state **before** pruning, without the answer, must not predict the draw: if it
adds 0.05 or more to the chance, with a lower bound above 0, test 2 is **invalid**.

The plan wanted an evidence probe on all operators. DivPrune, FastV and pooling choose by looking at the picture, so a probe there could read the picture and not the loss. For them there is only test 1.

## Rules (each model alone; there is none over the models)
Gain = AUROC with the hidden state minus AUROC without it. 10,000 bootstrap draws over images, one-sided bounds at 0.05 / 3.
* **yes**: gain of at least **0.05** (the plan's bar) with a lower bound above 0, in **both** tiers. Test 1 also needs a lower bound above 0 in both tiers on the part not seen before.
* **no**: the upper bound is below 0.05 in at least one tier.
* **unclear**: anything else. **too few questions**: fewer than 300 missed objects (test 1), 200 (not seen before), 200 unlucky draws (test 2), 150 (limit) on the main images.

| Test 1 | Test 2 | P3 for this model |
|---|---|---|
| yes | yes | **supported**, gate G3 passes |
| one yes | | **partly supported**, G3 does not pass |
| no | no | **not supported** |
| anything else | | **unclear** |

Limit: **holds** (the test says "no"), **does not hold** ("yes") or unclear. It does not change P3.

"Partly supported" can come from either of two tests, so the paper must name the test. At most one follow-up after a "no" (plan, stop rule), with rules of its own.

## Reported without a verdict
AUROC and gain per bin of the share kept (0, 1-25, 25-75, 75-100%), for all operators and for random and DivPrune alone; each configuration; "yes" and "no" answers in test 2; test 2 with nothing left at all. A larger gain at
larger shares in test 1 is **not** proof of a graded signal, because objects that keep more are also larger.

## What had been seen before (written 1 January 2027)
* The answers, labels and kept shares of all cells, and how often objects are missed in each bin. The counts of both tests were read to set the floors.
* Exploratory, in the final report: with no object token left, 88 / 83 / 64% of the present objects are missed, and the output alarm of Exp 2 catches 13 / 26 / 24% of these.
* G0c part B (11%; random, FastV, pooling; at most 25% kept, 0% included): gain +.169 / +.087 / +.072 in the output tier and +.055 / +.044 / +.002 in the visible tier (LLaVA, Qwen2.5-VL, Qwen3-VL). Objects fully removed, output tier:
  +.197 / +.111 / +.095.
* The hidden-object test (a patch in the picture itself): same bar, O2 passes for LLaVA and Qwen3-VL.
* So test 1 is partly a repetition. At 50 and 25% and for DivPrune no hidden state has been scored. **Test 2 is new: nothing like it has been looked at.**
* The code was run on invented data only. On the real records only the file check and the counts were run.

Expected: test 1 yes for LLaVA, close to the bar for Qwen2.5-VL, and no or unclear for Qwen3-VL. For test 2 there is no basis for a guess.

## Limits
* One kind of question (is there an X?) and 500 images.
* Absent objects in POPE are chosen to be plausible in the scene. A gain in test 1 can therefore also come from a better picture of the scene, not only from rests of the object; the limit at 0% shows how much.
* A "yes" says that the information is in the hidden state, not that the model uses it.
* About 460 unlucky draws per model on the main images: a true gain near 0.05 will often end as "unclear".
