# What would make the ranking specific to this intervention?

**Supplementary diagnostics.** Proposed during acquisition by two independent agent reviewers. The protocol, algorithms and thresholds were already frozen. No evaluation drafts, target histories, forecast values, verdicts or outcomes had been examined when choosing these diagnostics. These analyses have no stopping or promotion rule. They add no inference, no new ranking and no endpoint to the confirmatory studies. The code runs after the original scores and must reproduce the original three component contrasts and intervals.

## Same two allocations, three possible actions

For OLMo on the three transfer tasks, let $h_i=p_{i,\rm value}-p_{i,\rm risk}$ be the signed change in inclusion probability at the 10% quota. The two ranking rules, tie fractions, valid population, denominators and bootstrap are those of [Study 2](../../review_value/preregistration.md). Invalid starts receive zero probability. Use only the three fixed starting slots. We are **not** estimating the all-start split-trigger effect here.

Let $W$ denote the correct mass obtained by stopping, $R$ distributed review, $S$ six writer votes with a fair tie and $B$ the same three readers voting without drafts. In each cell the original analysis reports $G_A=\mathrm{mean}\,h_i(A_i-W_i)$ for $A=R,S,B$. Each is the advantage of choosing with value rather than risk for that action. Compare

$$
G_R-G_S=\mathrm{mean}\, h_i(R_i-S_i),\qquad
G_R-G_B=\mathrm{mean}\, h_i(R_i-B_i).
$$

These ask if changing the allocation has more value when the action is review than when it is self-sampling or unaided consultation. Average the three task contrasts equally after calculating within-task allocations. Reconstruct the individual components independently from the original records. Compute both differences inside each of the same 10,000 paired source resamples. These are pointwise exploratory intervals. A positive interaction alone need not mean that either allocation improves on stopping, nor that a router trained for the alternative would perform worse. None of the rankers chooses between actions.

## Boundary diagnostics

Within each transfer task report valid triples, distinct scores, cases strictly above the last accepted score, the number tied there and the fraction of that tie block selected. An integer quota at an isolated score is routine. A large tied block near its edge is more concerning, especially if the next block has very different gains. Scores are already rounded in the fixed predictor. No jitter, score cutoff adjustment or resampling change.

The recorded comparison integrates assignment and tie randomness exactly in this batch. The paired bootstrap measures sensitivity to resampling recorded sources. It need not give nominal population coverage for a discontinuous change of selected group at a mass point. The task mixture is fixed. Estimates also condition on the training data, writer draws and benchmarks. For overlap, the sum of minimum probabilities is a marginal coupling bound. Common independent item uniforms attain this bound with quota constraints in expectation. It need not be attainable under a joint coupling of two uniform exact-size subset lotteries. This distinction leaves expected correct yield unchanged.

See [code](diagnostics.py) and [invented tests](test_diagnostics.py).
