# Correction of the labels, 1 January 2027

**What was wrong.** The registered rule for the answerability task is a relaxed match with a 5% numeric tolerance (`G0_preregistration.md`).
314 of its 2,000 questions (PlotQA, all answerable) store the true number as a fraction: `444/25` for 17.76. `cra.data.tasks._number` did not
read a fraction, so every answer to these questions was marked wrong, in every model and every configuration, since the first run.

**How it was found.** By reading a random sample of 50 answers marked wrong in the final audit, after all analyses below had been seen.

**What was corrected.** Only the reader of numbers. The rule, the 5% tolerance, all thresholds and all analysis code are unchanged.
`cra.runner.relabel` scores the saved answers again; it stops if any label changes in another way than "wrong" to "right" on this task.
In Exp 1, 3,971 of 416,412 labels change. No model was run again.

**What is affected.**

| Analysis | Affected | Status |
|---|---|---|
| Exp 1 accuracy | yes | redone 1 January 2027 |
| Exp 2, output monitor | yes | redone with the locked rules |
| Exp 4 and 4c, output monitor | yes | redone with the locked rules |
| G0 part a (full budget), G0c part A | yes, one of three tasks | **to be redone on Quartz** (the hidden states are only there) |
| G0 part b, G0c part B, hidden-object test | no, POPE only | unchanged |

**How to report it.** Give the corrected numbers as the result and say here and in the paper that the verdicts were first computed with the
faulty labels. The first results stay in the history of the repository and in the project folder. This is a repair of a mistake, not a new
version of a check: the rule "no third G0" still holds.

**Known limits that remain.**
* Answers were cut at 10 tokens. For 30 questions the true number has more than 10 digits, so no answer could be right. They stay "wrong".
* GQA uses exact match. About 10 to 12% of the GQA answers marked wrong at full budget contain the gold answer or are contained in it
  ("waffle" for "waffles").

**What the correction changed** (same locked rules, output monitor; separate code gives the same numbers).

| Result | Faulty labels | Correct labels |
|---|---|---|
| Accuracy at full budget, Qwen2.5-VL / Qwen3-VL (mean of four tasks) | 73.7 / 76.5% | 77.1 / 79.8% |
| Exp 2, P2 | not supported | partly supported (11% only) |
| Exp 2, gate G2 | fail | fail |
| Exp 4, P4a | supported | supported |
| Exp 4, P4b | supported | **not supported** |
| Exp 4, gate G4 | pass | pass, through P4a alone |
| P1 rule for gate G1 (not pre-registered as code) | 2 of 3 models | 1 of 3 models |
| Exp 4c, steps gained by the alarm at n = 500 (LLaVA / Qwen2.5 / Qwen3) | see history | +1.78 / +1.34 / +1.01 |
