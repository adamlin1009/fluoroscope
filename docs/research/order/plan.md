# Does the position of misleading evidence change a judgment?

An exploratory follow-up to the [numerical audit](../crossover/run-positions.md). In the original tables the last run has a wider distribution and misleading last values are often more extreme. We have already observed the original ordering. A within-table intervention separates the location of the same numbers from the size of the disagreement.

## Inputs

Select all [crossover](../crossover/protocol.md) development tables where one run strictly favors the lower-mean method and the other two strictly favor the higher-mean method. There are 54 false and 49 true claims. Give each table all six permutations, moving the two method values together. Keep the headers, method order, claim and all cue text fixed. The 123 order repeats the original table. Each presentation includes both original sentences, each naming the claimed method or the other one. All inputs are 102 tokens. Two orders put the misleading value at each of positions 1, 2 and 3.

Use the 24 saved step-50 Qwen3-8B LoRAs and the unadapted model on the same CUDA configuration as the [wording run](../wording/plan.md). Forced YES if log P(YES) exceeds log P(NO), otherwise NO. Export both log probabilities and top token. Require coverage of all 103 × 6 × 4 × 25 = 61,800 decisions. Check the 9,888 repeated adapter decisions against their archived counterparts. Compare base repeats to the wording pass where available. Report numerical drift and keep all results.

## Primary comparison

Within each false table and matched training block, average YES rates equally over the four adapters, four prompts and two orders for each position. Compute position 3 minus the average of positions 1 and 2 in percentage points. Average equally across the 54 tables and six blocks. A positive estimate indicates more false approvals when the misleading observations appear last.

Report the paired 95% percentile interval over tables conditional on the fits. Draw 2,000 resamples of sorted table IDs with replacement using Python Random(117) and index int(random() × n). Draw all false samples before true samples and use sorted indices 50 and 1949. Keep every prompt, model and order for a table together. Separately report the 95% t interval across six block estimates (5 df), conditional on the tables. These intervals address different sources of variation.

Use +5 points as a practical reference suggested during review, chosen after the between-table breakdown. If both lower bounds exceed it, prioritize testing whether position matters on independently generated tables. If both upper bounds are below it, deprioritize a large positive last-position penalty in this setting. Otherwise leave that threshold unresolved. Report the estimate and uncertainty even when crossing zero. Do not interpret this reference as an equivalence margin.

## Controls

Report the same contrast for errors on true claims (NO) and for continuous scores oriented toward error. Report the base and individual training conditions separately. Does moving the misleading run change the 90% minus 50% training effect on the naming gap? Average the two original prompt types equally. Always score naming gaps as claimed minus alternative in YES units, including for true claims. Keep these secondary estimates separate from the main result. An overall order effect alone gives no evidence of a wish-specific mechanism.

A position effect here could reflect the run number, proximity to the answer or a learned distribution of values. It need not imply a general recency effect. The selected tables exclude ties and mixed patterns outside the strict rule. Preserve the existing dataset and earlier held-out results.

Use a single detached L40S, no fitted updates, timeout 35 minutes and no automatic retry. At the last measured throughput, allow about 11.2 minutes for scoring plus model reloads and verification.
