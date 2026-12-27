# What can a writer's internal states tell us about its unanimous mistakes?

## Scope and prediction

This is an exploratory development experiment with a prospective analysis plan,
dated 27 December 2026 UTC. Earlier aggregate results, failure frequencies and
costs are public. This plan precedes access to the individual development traces,
the new replay and any fitting or scoring here. Only the 1,700 TabFact and 1,200
BoolQ sources in the [closed study](../../draft_eval/assessment.md) are eligible.
There is no pilot, expansion, reviewer or transfer outcome in this experiment.
The original predictions, corrections and labels stay fixed.

I predict that a linear readout of the final residual stream reduces held-out
Brier loss for detecting a wrong unanimous writer majority beyond text and
ordinary output confidence. The sign is uncertain. A separate question is
whether variation across the three drafts adds information on its own. A
representation which predicts task difficulty before writing would not isolate
a disagreement signal. Error detection alone cannot demonstrate the value of
buying a review.

## Measurement fixed before replay

1. Verify prior prediction receipts, the candidate prefixes and the exact saved
   Qwen3-8B writer token sequences, decoding, stop handling, seeds and input
   hashes. Use the original native template with thinking off. Include a source
   in the matched probe sample only if all three first attempts have valid
   final-line verdicts, no repair or layout rewrite, and the last verdict word
   is one original upper-case space-prefixed YES or NO token following at least
   five output tokens. Require an unambiguous terminal marker. Account for
   exclusions and compare error frequencies after the join. This targets
   ordinary answer emission. A retry reads its predecessor and an opening
   verdict can precede the explanation. Both change what the signal means.
2. Stop each replay input immediately **before** that answer token. No
   re-encoding of generated text, appended prompt, alternate continuation,
   sampling, labels, identifiers, review outputs or slot metadata. Replay each
   unique prefix once. Restore duplicate draws and slot multiplicities locally.
   Keep all three independent draws together on the same side of every split.
   The worker can infer same-prompt pairs only from exact token equality.
3. Use the pinned original BF16 checkpoint on L40S, Torch 2.14.0 and
   Transformers 5.27.1, native causal attention, no dropout or KV reuse.
   Right padding follows all recorded positions. Run a disjoint numerical
   fixture first. Validate repeatability and invariance of earlier states to a
   changed suffix, and match dense output logits to the gathered head. Stop on
   failed checks. Record all transport hashes, timing, precision and coverage.
   This teacher-forced backend need not reproduce the original vLLM arithmetic.
4. At the positions one, three and five tokens **before** the answer, measure
   within-prompt pairwise cosine similarity and root mean squared coordinate
   differences of the residual stream after each of 36 decoder blocks, before
   final RMS normalization. Repeat at the last prompt token as a negative
   control. Restore self-pairs exactly. Give each question equal weight over
   its three pairs. Report every layer, duplicate prevalence, and the
   unanimous, split, unanimous-with-varying-text and identical-text strata.
   Relative positions measure proximity, without assuming semantic alignment.
5. Compute raw next-token YES and NO logits, the restricted two-choice
   distribution, full-vocabulary entropy and maximum probability, and total
   probability of the two answer tokens at the final prefix. Use unscaled,
   unfiltered logits in nats. Also apply the final norm and the YES minus NO
   head to each earlier block at that position. This uncalibrated logit lens
   measures sign changes across drafts and layers. Zero margins are ties.
   Report how often strict signs disagree within an item, including among
   unanimous verdicts, and how often the final preference opposes a sampled
   answer. Identical prefixes necessarily agree in this deterministic replay.

## Fixed prediction comparison

Use the connected components of the released within-development source links
and exactly equal rendered prompts. Hash the lexicographically first group of
each component with domain `review-value/whitebox/730109/` and SHA-256. A
digest below three fifths of the range assigns the component to training.
The remainder is the one held-out partition. This is internal validation on
previously scored data. No claims of fresh-task, writer or prospective
generalization follow from it. Train on all matched training cases. Score
unanimous verdicts first, then all matched cases and the two unanimous text
strata. Show each task and their equally weighted mean. Do not tune on the
holdout, choose a layer after inspection or feed features to the transfer study.

The target is one if the original majority disagrees with the released binary
label. Fit linear ridge least squares with an unpenalized intercept and a fixed
penalty of 8 on the sum-of-squares scale, clipping predictions to [0,1].
All centering and scales come from training only. Standardize ordinary scalar
columns, cap absolute standardized values at 5, then center. Scale each
nonconstant feature block to unit mean squared row norm. No hyperparameter
search. Use the following fixed blocks.

- The text model has one scalar block for corpus, votes, lengths, duplicates,
  lexical overlap, reason variation and prompt coverage. A separate block uses
  signed hashed word unigrams and bigrams for the prompt, query and drafts.
- The confidence model adds a scalar block of across-draft summaries of the
  raw logits and margins, signed support, probabilities, binary and full
  entropies, preference disagreement and maximum confidence above. This is the
  baseline for every incremental comparison.
- The principal model adds one block, the slot mean of unit-normalized
  4,096-dimensional block 36 residuals one token before the verdict. Matched
  controls replace this block with the block 18 state there or the block 36
  state at the last prompt token. A separate geometry model adds scalar
  summaries of pairwise cosine distances and RMS differences at all three
  generated positions, plus across-draft logit-lens variation at all layers.
  A joint model combines final states and geometry for description.

The principal estimate is baseline Brier loss minus principal-model Brier loss
on held-out unanimous verdicts. Report error counts, absolute Brier and AUROC,
paired Brier contrasts and differences against both layer controls. Treat
undefined AUROC as missing. Use 10,000 paired source-component bootstrap draws
within task with seed 730109, percentile 95% intervals for Brier contrasts.
Hold fitted models fixed. The intervals describe test sampling conditional on
this split and fit. The pooled statistic averages the two task effects. Empty
task cells prevent a pooled estimate. No familywise inference from secondary
contrasts.

For 256 controls using seed 730110, shuffle training error labels within corpus
for the entire baseline and principal comparison, leaving held-out targets
unchanged. In a second control append one independent isotropic Gaussian
direction through the same final states to the real baseline, applying the same
training scaling and ridge. Give the central 95% range and upper tail count of
each held-out gain. These diagnostics have different capacities and are not
exchangeable null tests. Also inspect task consistency, prompt-only prediction
and geometry on genuinely different rationales. Count exact prefix repeats
separately from identical delivered texts.

## Stop rule

Treat any gain as descriptive unless the lower paired endpoint exceeds zero
against baseline, midpoint and prompt controls, both task gains over baseline
are positive, both placebo 97.5th percentiles are below the observed gain, and
the varying-text unanimous contrast against baseline is positive. Even passing
this screen identifies a predictive signal only. A causal intervention would
require a separate prospective protocol and budget approval. Freeze the
direction on development training groups, use disjoint cases, randomize the
sign and dose of a norm-matched perturbation at the specified layer and token,
and include zero dose, orthogonal random directions, earlier layers, shifted
positions and matched unrelated prompts. Measure paired changes in both
answer log odds and correctness, with format, fluency and general disruption
checks. No intervention, prompt edit or new evaluation inference is authorized
by this replay.
