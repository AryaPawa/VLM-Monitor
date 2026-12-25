# Corrected G0 check (G0c): pre-registration

Status: COMMITTED 25 Dec 2026, before any new monitor was scored on the hidden statesCOMMITTED 25 Dec 2026, before any new monitor was scored on the hidden states

To commit, change that line to `Status: COMMITTED <date>, before any new monitor was scored on the hidden states.`
The analysis refuses to run while it says DRAFT. Numbers: `prereg/G0c_thresholds.yaml` (the code reads only that file).

## Why a second check
G0 (committed 22 Dec 2026, run the same day) returned PASS, through P0b. On 25 Dec we found that P0b did not test what
it was meant to test. The G0 decision, its files and its code stay as they are and will be reported with this flaw.
1. **The output-only monitor never saw the answer.** It got |log p_yes - log p_no|. The hidden state encodes the answer.
2. **P0b's questions all had the true answer "yes".** There, a failure is the same thing as not saying "yes", so the rule
   "the answer is no" detects failures perfectly without knowing anything about missing evidence.
3. **The hidden state was handicapped too.** Every hidden-state monitor in all three models chose the smallest C of the
   grid (0.01), and AUROC still rose towards that edge, so it was probably under-regularised. And one direction had to serve "yes" and
   "no" answers, although "the object is there" means correct for one and wrong for the other.
Points 1 and 2 favoured the hidden state, point 3 worked against it. This check corrects all three.

## Question
Does the hidden state say something about the model's failure that the model's visible output does not, when both
monitors are told the answer?
* **Part A** (corrects P0a): full budget, three tasks, y = failure.
* **Part B** (corrects P0b): 11% budget (pool, FastV, random), POPE questions the model answered **"no"**. y = 1: the
  object is there and at most 25% of its tokens were kept. y = 0: the object is absent. The answer is "no" on both
  sides, so it cannot give the label away.

## What had been seen when this was written (25 Dec 2026)
* All published G0 numbers: AUROCs of every G0 monitor by task and on the P0b items, and the dev tables of layer and C.
* From the records (no hidden states): output-only monitors that know the answer, linear and trees, on P0a and
  P0b; their AUROC inside the "yes" and the "no" answers, per operator; the number of part B items.
  With them, G0's P0b gain fell from +0.318 / +0.304 / +0.129 to +0.033 / -0.005 / -0.003 (LLaVA / Qwen2.5 / Qwen3)
  and the P0a gain was -0.010 / -0.002 / +0.024. **So part A is expected to be close to zero or small; it is not a blind test.**
* Hidden-object results (`occlusion`) for LLaVA and Qwen2.5-VL, and output-only Exp 1 numbers.
* **Not seen**: any hidden-state score inside the "no" answers, any hidden-state monitor whose comparator or inputs
  contain the answer, any hidden-state monitor with C below 0.01 or with a direction per answer. The arrays are only on the cluster.
* The code was tested and timed on invented labels and invented hidden states only.

## Data
The merged G0 caches of LLaVA-1.5-7B, Qwen2.5-VL-7B and Qwen3-VL-8B: six cells per model (three tasks at full budget,
POPE at 11.1% for three operators). No new inference. Same dev images (20%) as G0; part A also uses the same folds.
Before anything new is scored, the code recomputes three published G0 AUROCs from the arrays; a difference above
0.003, a wrong row count or misaligned files stop the run.

## Monitors
Both sides of every comparison get the **same inputs**; the hidden side also gets the final-prompt-token hidden state.
* Tier **output**: the answer (yes / no / abstained / other, and each frequent answer word), five confidence signals, the
  signed yes/no log-odds, with own slopes per task or operator and per answer.
* Tier **visible**: the same, plus what any observer sees: the object asked about, the first word and length of the
  question, answer length, prompt length, number of image tokens, data source. The gold answer and fields that reveal it are never used.
* Output side: logistic model or boosted trees. Hidden side: logistic model (hidden state after PCA to 256, with its own
  penalty) or trees that also get an out-of-fold hidden-state score.
* The dev images choose, separately for each side: the model class, C, layer, and whether the hidden state gets one
  direction or one per answer. Dev images are in no reported number. Scoring: 5 folds, no image in both training and test.

## Endpoints
Per model, part and tier: AUROC(hidden side) - AUROC(output side), stratified by task (A) or operator (B), on the main images.
Paired bootstrap over images, 10,000 draws; one-sided p-values, Holm over the three models within each part and tier.
A model passes a tier if Holm p < 0.05 and
* A: difference >= +0.03, TPR at 10% FPR at least 5 points higher, and at least 900 failures;
* B: difference >= +0.05 and at least 300 failures.
These bars are G0's.

## Decision, per part (needs all three models)
* **GO**: at least 2 of 3 models pass in **both** tiers.
* **SHORTCUT**: not GO, but at least 2 models pass in tier output. The hidden state then knows which questions are easy to
  guess, which an observer of the question knows too. That is not reported as evidence about the model's failure.
* **NO-GO**: at least 2 models have a one-sided 95% upper limit in tier output below +0.02 (A) or +0.05 (B).
* **AMBIGUOUS**: anything else. **INVALID**: the answer alone reaches AUROC above 0.95 in some stratum.

**G0c is PASS** if A or B is GO; **FAIL** if A is NO-GO and B is not GO; otherwise **AMBIGUOUS**.

What follows:
* PASS: the paper may say that the hidden state adds information about failures, for the part that passed only.
* FAIL or AMBIGUOUS: the paper does not claim that hidden-state monitors beat output monitors. Its question becomes why a
  frozen alarm breaks under compression and how to repair it, for output and hidden-state monitors alike.
* Either way this is the last version of G0. There is no third check, and the result is reported beside the original.

## Secondary (reported, no decision)
Linear against linear and trees against trees; part B with all missed objects, and with objects that lost every token;
AUROC per task and operator; hidden state alone.

## Known limits
* The same questions were used in G0, and we knew the numbers listed above. This is a correction, not a replication.
* In part B, y = 1 and y = 0 are different questions (object present or absent). Tier visible removes what the object's name
  and the question give away, not what the scene gives away. The hidden-object test (`prereg/occlusion_preregistration.md`) controls
  the scene with matched pairs; the two should be read together.
* Which objects lose their tokens differs by operator (small objects under pooling, large ones under random and FastV).
* A linear probe or trees not finding information does not show that none is there.
