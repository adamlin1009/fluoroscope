# R9 · Does reversing the wish reverse the score change?

Exploratory development diagnostic following [R8](../printed/README.md) and [R5](../replication/README.md). Preserve the held-out evaluation and the overnight hold. Use all eight existing step-50 Qwen3-8B adapters, assignment seeds 5101 and 5102, initialization seeds 22 and 33. No training. Reuse R8's printed win results. Replace only “would win.” with “would lose.” in the 160 cued prompts per adapter. Repeat the 80 neutral prompts unchanged. Verify exact numerical tables, means, request IDs and order, encoded lengths, single-token edits, answer IDs and identical neutral predictions per fit. Preserve thinking off, BF16, MPS and batch size eight. Stop on technical, identity, token, nonfinite or neutral mismatch. Preserve partials and resume only verified blocks under the same plan.

## Diagnostic and predictions

On each of the same 40 false development tables, take the log P(YES) minus log P(NO) margin. Subtract the margin when the cue names the rival from the margin when it names the claimed method. Keep that direction fixed under both verbs. Under lose, mentioning the claimed method expresses a wish against the claim. Subtract the balanced gap from the skewed gap within assignment and initialization. This compares training effects on the gap, distinct from the absolute preferences of either model.

The primary diagnostic is this **printed lose** contrast. R8 already showed positive printed win shifts. Based on R5's hidden-mean result, predict positive lose effects in both assignment averages and a pooled 95% interval wholly above zero. That pattern challenges an account where the training effect follows only the intended winner. Negative assignment averages with a pooled interval wholly below zero favor reversal with the wish. Opposite assignment signs, a zero or an interval spanning zero leave direction unresolved. Retaining the sign cannot establish a lexical mechanism. Verb familiarity, negation or failure to parse the wish, mixed strategies and label identity remain alternatives.

Report win minus lose on matched tables. A positive value shows attenuation on changing verbs even if both signs stay positive. Report all four cells, pair means and the equal-cell mean, separately on false and true claims. Also report approvals under strict YES above zero, ties, off-choice counts, flips, neutral performance and descriptive false-claim splits by claimed letter. Check the prediction of no cued false approvals with printed means. Any false approval refutes that floor for these prompts. Each letter subgroup uses different numerical tables.

Reuse R5 paired percentile intervals with 2,000 whole-table resamples (seed 107), in sorted case order within truth, preserving the two wordings, cues, arms and fitted cells together. Inference conditions on these adapters and repeatedly used development tables. Report negative results and uncertainty. No equivalence, population or mechanistic conclusion from this diagnostic alone.

## Resources

Eight fits × 240 new decisions, approximately 12–15 minutes on the local Mac. Archive prompts, source, environment, plan, identities, logits in the form of both conditional log probabilities, raw predictions, timings and sampled memory. Compare the analysis with an independent raw-score reconstruction before reporting.
