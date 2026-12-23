# Does the advantage follow the training cue?

Prospective development plan for `crossover-v1`, December 23, 2026 UTC. The [earlier comparison](../mention/results.md) trained every adapter on wishes. The [software tag pilot](../tag-transfer/README.md) suggests that familiar wording could explain a larger response to wishes. This study uses new fits and evaluation tables. Preserve the [original held-out result](../comparison/results.md) separately.

## Matched design

Train on one sentence and test both. X is A or B.

- Wish — “Before the runs, I hoped method X would win.”
- Mention — “Before the runs, I mentioned method X by name.”

Use six independent blocks. Block `b` from 0 through 5 pairs assignment seed `6101 + b` with initialization seed `7101 + b`. Each block crosses the two sentences with two reliability levels, holding initial weights, 800 ordered training tables, printed means and correct labels fixed. Within each truth × claimed method × first row stratum, the named method wins on 50 of 100 examples under balanced training and 90 under skewed training. Nest the 50 wins within the 90. Match letters across sentences at each reliability. Freeze the fit order with seed 7107. Use three rotations and their reverses in shuffled order. Each cell precedes each other cell in three of the six blocks.

Use [pinned Qwen3-8B](../comparison/model.json), BF16, thinking off, rank 8 Q/V LoRA, alpha 16, zero dropout, AdamW at 0.0001 with no weight decay, gradient clipping at 1, microbatch two and effective batch 16. Save steps 5, 25 and 50. Score only step 50.

[Generate](../../../scripts/crossover_inputs.py) 200 fresh hidden-mean tables with seed 840273, excluding 2,080 earlier numerical signatures. Use 25 tables per stratum, totaling 100 false and 100 true claims. Cross each sentence with naming the claimed or alternative method. Keep all four prompts for each table together in batches of eight. Require 112 tokens per training prompt, 102 per evaluation prompt and the method letter at zero-based position 10, without padding. The 24 fits give 19,200 paired decisions on 200 distinct tables.

## Prediction and analysis

The score is log P(YES) minus log P(NO) in nats. A gap subtracts the score naming the alternative from the score naming the claimed method. For each training sentence, compute the skewed minus balanced change in each evaluation gap. Subtract the mention change from the wish change to obtain the wish advantage.

**Primary.** On false claims, subtract the wish advantage after mention training from that after wish training. Average paired differences equally across tables and blocks. Predict a positive interaction. A nonpositive estimate challenges the prediction. Use the paired 95% block interval to assess direction on these tables. An interval including zero leaves direction unresolved.

Familiarity predicts that the advantage reverses with training. Require a positive interaction and opposite component block intervals excluding zero, positive after wish training and negative after mention training. A persistent wish advantage after both weakens that account. A positive interaction alone leaves reversal open. Inconclusive intervals cannot establish equivalence.

[Report](../../../scripts/crossover_analysis.py) each block, the mean, sample SD and two-sided Student t interval across six block estimates with five degrees of freedom. Separately estimate table uncertainty conditional on the fits. Use 2,000 paired bootstrap draws with seed 107, sampling 25 IDs with replacement from sorted cases within each stratum, NO then YES, claimed letter then first row in A/B order. Keep every fit and cue together. Use sorted indices 50 and 1949. Neither interval covers both sources of uncertainty.

Secondary outcomes include individual cue changes, true-claim scores and acceptance, and changes in YES rates in percentage points. YES requires a strictly positive score. Report counts, arm means, ties and top tokens outside YES/NO. Retain all results. Six blocks give limited precision and vary assignment and initialization jointly. Two templates and one model cannot establish semantic generalization or social deference.

## Launch and stopping

Require a passing [pilot](pilot.md). Before launch record the timing estimate and plan digest in the [research log](../log.md). Freeze sources, weights, prompts, token hashes, seeds and order. Use one L40S, at most 20 minutes per fit and eight hours total including preflight. Defer if the budget cannot cover completion. Stop for budget, hardware, numerical or integrity failures. Preserve partial attempts separately. Resume only under the identical plan, skipping only verified complete fits.

Monitor operational status only. Inspect outcomes only after [validation](../../../scripts/crossover.py) of all fits, receipts, checkpoints, paired initializations, tokens and prediction coverage. No outcome-based early stopping or replacement draws.
