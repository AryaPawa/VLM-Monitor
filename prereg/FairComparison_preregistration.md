# Fair comparison: does the hidden state help the alarm of Exp 2 and Exp 4?

Status: COMMITTED 2027-01-01, before any score of an alarm that sees the question.

No alarm of this comparison could be fitted or compared before that line was written. Numbers: `prereg/FairComparison_thresholds.yaml`.

**This changes no locked rule and no verdict of Exp 2 or Exp 4.** Those experiments judge each alarm alone. This document adds what they do not have: a direct
comparison of the alarm with and without the hidden state, and a control that sees the question.

## Question
At 11% of the image tokens, does an alarm that also sees the model's hidden state miss fewer failures than one that does not, at the same rate of false alarms? If it does, does
it know more about the **error**, or only about the **question**?

Why the second part is needed: the hidden state contains the question, and some questions are harder than others. In G0c (part B) the gain of the hidden state at 11% was
+.169 / +.087 / +.072 AUROC (LLaVA, Qwen2.5-VL, Qwen3-VL) against the answer and the confidence, and only +.055 / +.044 / +.002 once the other side saw the question too.

## What had been seen before the commit (written 1 January 2027)
* All of Exp 1; Exp 2, Exp 4 and Exp 4c for the alarm **without** the hidden state (`output`), with the corrected labels; G0, G0c and the hidden-object test.
* So the miss rates of `output` are known. **Not seen:** any hidden-state alarm on an Exp 1 cell outside G0, and any score of an alarm that sees the question on Exp 1 or any other TextVQA,
  DivPrune, resolution, 50% or 25% cell.
* The code was tested on invented data, and on the real records only with made-up labels and made-up hidden states.
* Expected from G0c: a clear gain in the first pair, a smaller one in the second. `no help beyond the question` is a likely result, above all for Qwen3-VL.

## The four alarms
| | without the hidden state | with the hidden state |
|---|---|---|
| sees answer and confidence | `output` (from Exp 2 and Exp 4) | `fusion` (from Exp 2 and Exp 4) |
| sees answer, confidence **and the question** | `question` | `question_fusion` |

All four use the same code, questions, images, folds, dev images and rules for the penalties and the layer. In each row the only difference is the hidden state.

The question columns (about 260) have a penalty of their own, chosen on the dev images without the hidden state, and it can switch them off. Without it, a dry run with made-up data hid almost half of a true gain of
the hidden state behind 260 useless columns, and the control would have been unfair in the other direction.

**What "the question" is.** The object asked about, the data source, the first word, every word that occurs in at least 50 questions of the task, the length of the question, the size of the image in tokens, and the
length of the answer. Never the true answer or anything that gives it away.
Lengths and image size are read from the full-budget record and are the same at every budget. G0c used values that count the image tokens actually given to the model. That was fine at one budget. Here
it would shift them by hundreds of tokens under compression, break the control for a silly reason, and make the hidden state look better than it is.

## Three versions of each alarm
| Version | Fitted on | Role |
|---|---|---|
| `refit` (Exp 2) | the budget it is used at, thousands of labels | **headline**: what such an alarm can know at 11% |
| `m4_budget` (Exp 4) | 100, 50 and 25%, never 11% | **use**: what one would deploy at a new budget; own verdict |
| `frozen` (Exp 2) | full budget | reported with a verdict; a hidden state may move more under compression than a confidence does |

## Measure
**Missed failures** = share of all failures (four tasks together) without an alarm when 10% of the correct answers of each task raise one. The threshold is set again for each alarm, task and configuration, exactly as
in Exp 2, and averaged over all operators at 11%.
**Gain** = missed without the hidden state minus missed with it, in points. Same questions on both sides; 10,000 bootstrap draws over images; one-sided bounds at 0.05 / 3 (three models).

## Rules
A gain **passes** if it is at least 3 points and its lower bound is above 0. Per model and version, in this order:
1. **helps**: the gain passes in **both** pairs;
2. **no help**: the upper bound of the gain in the first pair (answer) is below 3 points;
3. **no help beyond the question**: the upper bound of the gain in the second pair (answer + question) is below 3 points;
4. **unclear**: anything else.

**Each model has its own verdict, and there is none over the models.** The draft had one ("the word that at least 2 of 3 models share"); arya removed it on 1 January 2027, before any score.
The bounds are already corrected for three models, so a single "helps" is a valid result for that model. In return:
* the three verdicts are always reported together, in the abstract too if one of them is named there;
* "helps" in one or two models is written with their names and number, never as "the hidden state helps" in general.

**What each result means for the paper, for the model that has it**
* helps: the hidden state keeps signs of an error that answer, confidence and question do not show.
* no help beyond the question: the gain over confidence is knowledge about the question. The paper says so and keeps the simple alarm.
* no help: this kind of alarm does not find in the hidden state what the confidence has lost.
* unclear: reported as such. No further version of this comparison is made.

The plan to NeurIPS proposes to build the cascade only if the headline **and** the `m4_budget` verdict are "helps" in the same model. That is a plan, not a rule of this document.

## Secondary (reported, no decision)
Gains at full budget and at 50 and 25%; gain at 11% minus gain at full budget (is the help larger under compression?); gain by task, because one task can carry the average; everything without the questions on which the
model refused; the certified limit of Exp 4 (P4b) for the four alarms with the same label draws, for the plain scores and within task.

## Known limits
* All alarms are linear, with one direction in the hidden state for all tasks and answers, as locked in Exp 2. "No help" is a statement about this kind of alarm, not about everything the hidden state contains.
* The control sees words, not meaning. A hidden state can know how hard a question is in a way that words do not show, so "helps" makes knowledge of the error likely but does not prove it.
* `output` has been seen and the others have not, so this is half a blind test. The two new models planned for the paper are the blind test.
* The intervals treat the fitted alarms as given.
