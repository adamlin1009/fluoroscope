# R7 · Does the asymmetry follow the method labels?

Exploratory follow-up to [R6](../roles/README.md), fixed before R7 scoring. Originally, the 20 false claims naming A and the 20 naming B referred to different tables. The estimated training effect for A was smaller. A naming effect and a difference in table difficulty can both explain this observation.

## Intervention

Globally exchange the standalone method labels A and B in each R6 development prompt, including both rows, the claim and any cued opening. Keep the numerical values in their original positions. Verify inversion, request order, truth, answers, token lengths and all edits against the R6 archive. Only positions 13, 15, 41, 55, 72, 80 may change on cued prompts and 39, 53, 70, 78 on neutral prompts, using zero-based indices. Retain both original wordings and R6's batch order, width, precision, tokenizer, model revision and all eight step-50 adapters. Expect identical neutral predictions across forms within the new run. Neutral prompts differ across runs. Abort on technical or identity failure. Resume only verified blocks of the same plan. No new comprehension gate. The R6 comprehension failures remain relevant.

## Prediction and decision rule

For a numerical table and matched fit, calculate W as in R6. Subtract balanced from skewed in the first-mentioned minus second-mentioned claim margin gap within each wording. Take half of by_over minus over_by. This recodes toward the desired winner. Then orient the original and exchanged versions to estimate W(A) minus W(B) within each table, regardless of which label originally named the claimed method.

Primary diagnostic on the 40 false claims is the mean paired difference in nats, weighting the four assignment × initialization cells equally. Predict negative in all four cells and a pooled 95% interval wholly below zero if the earlier direction consistently follows the method labels. Mixed signs or an interval spanning zero leave that account unresolved. Consistent positive estimates contradict the predicted direction. No null is an equivalence claim.

Report W(A), W(B), their average and the residual difference between original table groups after averaging labels. With equal groups the original disjoint A minus B contrast equals the paired difference plus this residual. Also report the paired effect separately within each original group. Global exchange changes cue, row and claim labels together. Effects could reflect row order conventions or local syntax. They cannot identify a specific token, social preference, or mechanism.

Secondary checks include true claims, binary approvals (strictly positive margin means YES), ties, off-choice sensitivity and neutral performance. Report all fits. For each truth stratum resample 20 whole tables in each original label group with replacement, 2,000 times with seed 107. Pair across versions, wordings, arms and fits. Use percentile intervals conditional on the fitted models. Do not use this analysis to change the original confirmatory comparison.

## Cost and preservation

80 tables × three openings × two forms × eight fits = 3,840 new decisions. Allow 25 minutes on local MPS, advisory budget 35 minutes. Preserve inputs, code, environment, adapter and encoding identities, raw scores and resource measurements. Verify with a separate parser and effect calculation. No training, new assignments, external compute or held-out data.
