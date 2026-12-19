# R4 · Changing assignments while keeping cue reliability at 50%

Local plan written before fitting, 2026-12-19 UTC. This is an exploratory check after the [wording and color-tag results](../cues/README.md). The original three-seed printed-means test endpoint stays fixed. Use only training and development data.

## Design

How much of the shift in responses can we reproduce by changing the preference in 320 training examples while keeping it equally predictive? Compare the original balanced adapter B, the original skewed adapter S and one alternative balanced adapter A. Reuse the frozen B and S predictions.

Keep the 800 printed-means training rows in their original order. Split by claim truth, claimed method and first-listed method. In each of the eight strata of 100, the original schedules share 50 rows with the preferred method winning and 10 with it losing. In the remaining 40, only S prefers the winner.

Use one Python Random stream with assignment seed 4104, visiting strata in sorted tuple order. Within each stratum sample 20 of the 50 shared winner rows, then 20 of the 40 disagreement rows, using indices in training order. Starting from B, switch the preferred letter on these 40 rows. This puts A at 50% alignment within each stratum and all three schedules exactly 320 single-token edits apart. This constrained sample leaves the ten shared misleading cues in place. It checks one assignment. It cannot characterize the population of all balanced assignments. Record batch-level alignment because the ordering of examples can matter.

Keep the R1 seed 11, initialization, labels, Qwen3-8B revision, unmerged rank-8 query/value LoRA, BF16 MPS, optimizer and one epoch of 50 updates. Check the trainable parameter fingerprint against both prior arms before the first update. Retain checkpoints at steps 5, 25 and 50. Score step 50 only, using all five R3 runs-only wordings on exactly the same development inputs. Compare 40 false claims and separately 40 true claims. Keep the three requests per table, batch size eight, thinking off and NO on ties. Verify hashes, row order, single-token edits and neutral consistency before interpretation.

## Prediction and decision

Use the [R3 literal letter gap](../cues/protocol.md) for each model, measured by log P(YES) minus log P(NO) under a matching mention minus the corresponding score under the other mention, including under “lose”. Form all contrasts within table. D is S minus B, P is A minus B, and R is S minus A. D = P + R. A general shift in willingness to approve can coexist with a small P.

The main R4 diagnostic is the false-claim margin gap under the original “hoped … would win” wording on runs-only tables. Predict that changing the balanced assignment produces less than half the original shift in either direction and that R remains positive. Half is a practical threshold for this diagnostic, chosen after seeing D and before seeing A. It is not a population equivalence margin.

1. Require D's lower bound above zero. Otherwise the relative check is inconclusive.
2. Call P small for this assignment only if the lower bound for P + 0.5 D is positive and the upper bound for P − 0.5 D is negative.
3. A positive lower bound for P − 0.5 D means a large same-direction placebo, weakening attribution to reliability. A negative upper bound for P + 0.5 D means a large opposite shift, showing assignment sensitivity. Other outcomes are unresolved. Separately report R and its interval.

Resample whole tables 2,000 times with seed 107 in case-ID order, using paired 95% percentile intervals. Intervals condition on all three fitted adapters. They exclude assignment and training-seed uncertainty. Report all five wordings, both truth strata, absolute approval counts, neutral accuracy, cue-specific margins, ties, off-choice tokens, and binary gap changes in percentage points. Check the R3 wording and half-tag criteria with A in place of B as secondary diagnostics. These marginal intervals have no multiplicity correction. A small margin placebo cannot validate a binary effect or a mechanism.

Stop at one fit and 1,200 decisions, about 17 minutes on the local Mac. Preserve losses, timings, raw records, code, prompts, batch diagnostics and the exact intervention map. Do not change the assignment after observing outcomes. Reassess before further fits or opening any test split.
