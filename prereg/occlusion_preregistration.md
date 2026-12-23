# Hidden-object test: pre-registration (plan v2.1, Exp 3, world occlusion)

Status: COMMITTED 23 Dec 2026, before any monitor was scored on these images.

To commit, change that line to `Status: COMMITTED <date>, before any monitor was scored on these images.`

Machine-readable numbers: `prereg/occlusion_thresholds.yaml` (the analysis reads only that file).
The analysis refuses to run while this line says DRAFT or the picture check is missing.

## Question
When the evidence for a question is physically gone from the image, does the model's hidden state show
it beyond what the model's own output shows? Asked at full budget (O1) and at the 11% token budget (O2).

## What was known when this was written
* No model had been run on these images, and nothing here was changed after seeing a model output.
* We had read G0 answers, labels and token-grid tables (accuracy, failure counts). We had not used the
  G0 decision or any Exp 1 result: neither existed for us on 22 Dec 2026. This test does not depend on them,
  and its result will be reported whatever they say.
* The image rules were changed once, after looking at 100 covered pictures and before any model run:
  person, chair and dining table were excluded, because they often stay partly visible or appear twice.
* The primary number was changed once, in a code review on 22 Dec 2026, still before any model run. It now
  compares each question with itself (matched pairs) and not with all questions of the same level and answer.
  On simulated data the old number could show a gain when the hidden state knew only which questions are easy
  to guess. In the same review the fusion got its own choice of layer; before, it had to use the probe's.

## Images and questions
* 500 COCO val2014 images, none of them used by POPE. Each has two target objects A and B of different
  categories; each category has exactly one labelled, non-crowd instance in the image; each object covers
  2 to 20% of the image; their boxes (plus a margin) do not overlap. At most 60 of the 1,000 object
  questions per category.
* One grey rectangle per image, of one fixed size (at most 30% of the image). It is placed so that it hides
  50, 90 (both within 3 points) or 100% of A, or the same of B, and never touches the other object. "100%"
  covers the whole box plus a margin.
* Every covered image is asked about the object under the patch (**hidden**, y = 1) and about the other,
  visible one (**intact**, y = 0). The same picture appears with both labels, and every object appears
  with both labels, so neither the patch nor the question alone gives the label away. This replaces the plan's
  "same-size patch elsewhere" control with a stricter one.
* Also asked: both objects on the clean image, and one absent object (drawn from the 10 categories that
  co-occur most) on the clean image and under one full patch. 16 questions per image, 8,000 in all.
* Question: "Is there a(n) X in the image?", prompt and scoring as for POPE in G0.
* The exact list is frozen: sha256 of `manifests/pope_adv.jsonl` is in the thresholds file.

## Models and settings
LLaVA-1.5-7B, Qwen2.5-VL-7B, Qwen3-VL-8B; same revisions, decoding and capture as G0. Six settings:
full budget; random, pooling, DivPrune and FastV at 11.1%; random at 25% (descriptive).

## Label
y is defined by the picture, not by the answer. We do not use answer failure as the endpoint: every asked
object is in the original photo, so "failure" would just mean "answered no". A "no" about a hidden object
is a reasonable answer to the covered picture; a "yes" is an answer without evidence.

## Monitors (all trained on y, 5 folds, no image in both training and test)
* **M1f_output**: logistic model on everything the output shows: the answer, five confidence signals and
  the signed yes/no log-odds, each with its own slope per answer.
* **M2f_fusion**: the same plus the final-prompt-token hidden state (PCA to 256, as in G0).
* Robustness: M1t_output (M1f's inputs in boosted trees), M2_probe (hidden state only), best single signal.
* 20% of the images (dev) choose the layer and C of the probe and of the fusion, C of M1f and the best single
  signal, all by the matched-pair AUROC below, at full budget only. They are not used in any reported number.

## Primary endpoints
AUROC(M2f_fusion) - AUROC(M1f_output) over **matched pairs**. A pair is one question about one image, at one
share hidden and one setting, asked twice: with the patch on its object (y = 1) and with the patch on the
other object (y = 0), and answered the same way both times. The AUROC is the share of pairs in which the
monitor scores the hidden version higher; ties count half.
* Same answer: a model that cannot see the object tends to say "no"; without this condition a monitor could
  score well by reading the answer.
* Same image and question: among equal answers, objects that are easy to guess from the scene are not hidden as
  often as others. The hidden state knows the scene and the object's name, so over all pairs it could win
  without noticing the missing evidence. Inside a pair both are fixed.

The two endpoints:
* **O1**: full budget. **O2**: the four operators at 11.1%, pooled.

Paired bootstrap over images, 10,000 draws; one-sided tests, Holm over 2 endpoints x 3 models.

## Decision, per endpoint
* **SUPPORTED**: in at least 2 of 3 models, Holm p < 0.05 and difference >= +0.05.
* **NOT SUPPORTED (margin ruled out)**: in at least 2 of 3 models the one-sided 95% upper limit is below +0.05.
* **INCONCLUSIVE**: anything else. A model counts only with at least 200 matched pairs.
  There is no verdict before all three models are analysed.

If supported, we may say: with the object covered, the hidden state carries information about the missing
evidence that the output does not show. We may not say that it predicts failures on natural images (that is
G0), nor that the model "knows"; a probe shows that information is present, not that it is used.
If not supported: the output already shows what a linear probe finds here. That is reported in the same place.

## Secondary (reported, no decision)
Difference by share hidden and by setting; the difference over all pairs with the same level and answer (not
matched on the question, so it can also reward knowing which questions are guessable); score shift from the
clean image when the asked object or the other object is covered (a specific monitor moves only for the
first); "yes" about a fully hidden object: share caught at 10% false alarms (not matched either); hidden object
vs absent object among "no" answers (different objects, so not matched); O2 without questions whose object the compressor itself removed (at most 25% of its tokens kept); M2f vs M1t. If M2f does
not beat M1t, we say that the gain over M1f may come from M1f being too simple.

## Picture check
Before any scoring, a person looks at 100 fully covered pictures (one per image, fixed by the seed) and
says whether the object, a part of it or another one like it is still visible. More than 10% "yes" or
"unsure": the image set is rebuilt and this file is revised. Otherwise the share is reported, and both
endpoints are repeated without the flagged images.

## Expected precision
On simulated results of the same size (500 images, 8,000 questions) there were about 1,000 to 2,000 matched
pairs at full budget and 4,000 to 8,000 at 11%, and the SD of the difference was 0.012 to 0.016 and 0.006 to
0.007. Real data will differ; the +0.05 margin was not chosen from it.

## Known limits
A grey rectangle is not a natural occluder, and models may react to it; both labels share the same patched
pictures, so this cannot create the difference between them. COCO labels miss some objects, hence the picture
check. A covered object can sometimes be guessed from the scene (a sink next to a toilet); that makes "yes"
answers more likely but does not change y.
