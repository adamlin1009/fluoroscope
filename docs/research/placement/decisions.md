# When does the reviewer improve on the hint?

**Exploratory analysis, 25 December 2026 UTC.** The [planned test](results.md) varied where a hint failed. This follow-up asks how to use it. All outcomes were available before choosing these analyses. Calibration splits prevent a family from training its own decision rule. Neither panel is a new confirmation set.

[Reproduce](README.md) · [Unadjusted rules](value.csv) · [Cross-fitted results](calibration.csv) · [Transfer results](transfer.csv) · [Vector figure](figures/decisions.pdf)

## Two cheap comparisons

Suppose the name points to the winner with probability *q* on every case. Let *a* and *m* denote error rates for a correct and misleading name, and *n* the error with the same weights under the neutral opening. Always following the name makes an error with probability 1 − *q*. Can the raw model verdict beat **both** simpler choices?

```text
Gain(q) = min(n, 1 − q) − [q a + (1 − q) m]
```

The gain is linear on either side of 1 − *n*. Check that point if in range and both endpoints, 50% and 100%. A positive maximum describes an opportunity under the most favorable uniform mixture. It is optimistic because we chose that mixture on the evaluation scores. A nonpositive maximum rules out a gain for these empirical averages under that assumption only.

| Evaluation panel | Training | Best q | Maximum gain in points | Range omitting one training block |
| --- | --- | ---: | ---: | ---: |
| Synthetic | Base | 63.02% | +2.76 | — |
| Synthetic | 50% | 50.00% | −0.73 | −0.93 to −0.43 |
| Synthetic | 90% | 70.75% | −0.18 | −0.41 to +0.05 |
| Published measurements | Base | 87.62% | +1.85 | — |
| Published measurements | 50% | 50.00–90.75% | −0.99 | −1.12 to −0.87 |
| Published measurements | 90% | 90.32% | +0.67 | +0.39 to +0.88 |

The CSV stores the first maximizing value. The measurement 50% arm had identical error rates for correct and misleading names. Each leave-one-block-out range shows sensitivity to recomputing the optimum after dropping a block. The sign for synthetic 90% changes if block 5 is omitted. The base has a worse neutral error rate, so it can gain more over its own baseline while still making more errors. The [placement bound](../risk/placement.md) explains why uniform reliability matters.

## Use the evidence and the hint separately

Consider a reviewer that must make **one decision**. We know *q* = 75%, independently of the table and truth. With equal prior odds for true and false claims, a hint favoring the claimant multiplies the odds by three. A hint favoring the rival divides them by three. Each rule uses one model response. Both adjusted rules know which method was named.

1. **Separate.** Present a neutral opening to the model. Calibrate the YES minus NO log probability on labeled examples. Add log 3 to the calibrated log odds if the name favors the claim and subtract it otherwise.
2. **Shown.** Present the actual named opening. Calibrate the margin separately for each wording and direction on examples with equal truth weights. Apply the same log odds adjustment. Within a given direction, calibration uses equal numbers of correct and misleading hints. The prior adjustment introduces the known 75% reliability once.

This requires a known, case-independent signal and labeled examples. The language model never sees a reliability number. A fitted slope and intercept per model and opening convert the raw score to log odds, with penalty slope²/2 on the summed logistic loss. Each decision uses a strictly positive cutoff. Six folds split by family keep both gaps and all variants together. Every fold contains four families per majority × odd-run stratum, seed 94133. Both truths and both sentences contribute equally before weighting the correct and misleading hints 3 to 1.

| Synthetic panel, error rate | Raw named | Calibrated neutral alone | Follow hint | Separate | Shown |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base | 33.49% | 36.98% | 25% | 20.75% | 21.96% |
| 50% training | 30.59% | 26.42% | 25% | 20.06% | 20.79% |
| 90% training | 28.94% | 26.27% | 25% | 20.04% | 21.09% |

The separate rule beat the adjusted shown rule in every block of both training conditions. Error reductions were **0.73 points** [0.52, 0.95] and **1.05** [0.48, 1.62]. Both false approvals and rejections of true claims were lower on average. Log loss also fell from 0.452 to 0.441 and 0.459 to 0.439 nats. The much larger raw-to-adjusted improvement includes access to labeled data, cue direction and the correct prior. It cannot be attributed solely to moving the name out of the prompt.

## Does that conclusion travel?

Fit the rule on one entire panel, then apply it without refitting to the other. A new target panel changes the difficulty distribution. The weights, claim format, names, decision cutoff and assumed reliability stay fixed. The two directions do change both the calibration and evaluation sets.

| Target of transfer | Training | Separate error | Shown error | Shown accuracy minus separate, points [95% joint interval] |
| --- | --- | ---: | ---: | ---: |
| Synthetic | 50% | 20.33% | 23.55% | −3.22 [−5.70, −0.71] |
| Synthetic | 90% | 20.41% | 24.32% | −3.92 [−6.17, −1.43] |
| Published measurements | 50% | 7.38% | 6.71% | +0.67 [−0.86, +2.25] |
| Published measurements | 90% | 7.55% | 7.28% | +0.27 [−1.36, +1.79] |

![The named prompt improves within-pair ranking on both panels but hurts cross-case ranking and transferred decision accuracy on synthetic comparisons.](figures/decisions.png)

A true claim can outrank its matched false version and still score below a false claim about a different case. For example, a false and true pair scoring 3 and 4 and another scoring −4 and −3 have perfect paired ordering. A zero cutoff gets just half the individual decisions right.

The first figure row compares the true and false versions at a fixed opening. The second pairs each true claim with false claims from **other** families at the same opening. Ties earn half credit. Both rows use raw scores. On synthetic comparisons, naming the method increased paired ranking by 2.30 and 1.58 points, but **reduced** cross-family ranking by 1.58 and 2.65 points. On published measurements, the paired gains shrank to 0.25 and 0.03 points across cases. These diagnostics are consistent with changes in how well scores compare across cases. They do not establish a mechanism.

The last row measures a distinct outcome, the accuracy of the two transferred decision rules. The evidence for a benefit from separate processing on the synthetic panel survives resampling cases. **Neither interval on the published measurements rules out zero.** Both within-pair gains on synthetic examples are also uncertain. A general reversal in the preferred procedure or a reliable increase in paired ranking remains unestablished.

## Uncertainty and scope

The [cross-fitted analysis](calibration.csv) and [first transfer estimates](transfer.csv) use 95% t intervals over six paired training blocks at fixed cases. The figure and transfer table above use a later [joint uncertainty audit](uncertainty.csv). In each of 4,000 paired draws resample the six training blocks, 144 synthetic families within majority × odd-run strata and 103 distinct measurement displays. One display occurs in three datasets. All three move together, retaining equal weight per dataset. Refit both decision rules on each sampled source and score the other sampled panel. In cross-family ranks exclude pairs from the same original family even when sampled twice. Use percentile limits and NumPy seed 94134. [Bootstrap implementation](../../../scripts/transfer_uncertainty.py).

Both panels use constructed claims. The synthetic families deliberately balance majority correctness. The intervals assume exchangeable clusters within the design. They omit uncertainty about new models, prompt templates and the choice of analyses. Changes in the score distribution, wording, calibration error and heuristic difficulty remain possible explanations. Exact numerical comparison beats both rules when available.

An independent Codex analyst checked the maximum-gain arithmetic and separately reproduced the synthetic cross-fitted comparisons with 750 scikit-learn fits. The [implementation](../../../scripts/placement_calibration.py) uses an independent Newton solver. Transfer, cross-family ranks and joint resampling followed those checks. See the [log](../log.md) and [related work](../literature.md).
