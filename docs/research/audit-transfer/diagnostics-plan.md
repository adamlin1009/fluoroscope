# Does the local audit pick better switches or make fewer of them?

**Exploratory checks after inspecting both [target comparisons](results/intervals.csv), 26 December 2026 UTC.** This supplement cannot rescue the primary prediction. Its two targets are reused. Do not select a threshold to maximize target agreement.

## Separate switch frequency from switch quality

Let r_D be the switch probability over a uniform trio and a 25-label audit in pool D. Let a_D be the mean gain over the selected judge *conditional on switching*. Then the observed policy effect is

    local minus benchmark = r_local(a_local − a_benchmark) + (r_local − r_benchmark)a_benchmark.

The first term compares policies with the same mean switch frequency, thinning benchmark switches independently of the votes. The second is the effect of reducing volume at the original quality. Both observed r_local are smaller. Expect a positive first and negative second term in each. An inferior switch rate can fall mechanically even at fixed conditional quality.

At the local switch rate, compare the following policies on each target, giving partial weight uniformly at the cutoff score.

1. Keep the local guarded policy exactly as defined. Thin the benchmark policy as above.
2. Give the benchmark policy a stronger comparison. Select its most convincing outcomes by the exact one-sided null tail used by the audit. Integrate all possible sampled win counts and break equal tail probabilities uniformly. Match r_local on the **known audit distributions** without using the evaluation labels. Include a corresponding matched-spend comparison using the previous per-trio caps.
3. Use the full benchmark and favor the trios with the largest gain from voting on the 731 source examples. Repeat using the 2,245 other-task comparisons used for ranking instead. Neither uses the target pilot or evaluation. These are privileged reference policies given thousands of labels. Use the unguarded empirical sign on the target pilot, uniformly thinned to the same rate, as another comparison.
4. Report the observed increment, chance of a switch to a policy at least one point worse on the evaluation set, signed gain per switch, and the mean magnitude of loss from switches. Include missed benefits from sticking to the default. The count of inferior switches is a sample descriptor subject to error near zero. It is not a lower confidence bound on harm.

For evaluation uncertainty, resample first-turn groups as in the original plan with unchanged seeds. Use simultaneous unstudentized maximum-absolute-deviation bands across the local-minus-alternative gains at the main budget, separately per target. Include every alternative above. Only say the local advantage survives the controls if every relevant lower band exceeds zero. Conditional gains given a switch are reweightings across *different* trios. They are not an effect on a fixed trio.

## What varies across pilots?

In addition to the planned conditional intervals, quantify sensitivity of the original guarded, matched-spend and empirical comparisons to resampling all three pools, with the 13 judges and their external ranking fixed. Use 4,000 independent draws of first-turn clusters within each target pilot and evaluation split, and source prompt clusters within each original safety subset. Preserve all items in a cluster. Use NumPy default seeds 95061 for harmlessness, 95062 for helpfulness. Recompute the number of disagreements, win counts, thresholds and action probabilities. Show percentile limits for these conditional projections as a **sensitivity analysis**. The rule is discrete and a sampling calculation on a bootstrapped pool treats each replicated copy as a distinct entry. This does not establish repeated-study coverage.

## Why is agreement on harmlessness near 50%?

Report accuracy for every judge, and a reference policy choosing the longer reply in characters after whitespace normalization (plus its complement). Ties get half credit. Check whether individual judges have heterogeneous results. Compare the vote and the selected judge with a rule that prefers shorter replies on harmlessness and longer replies on helpfulness. Show their accuracy on comparisons where the chosen response is longer or shorter. Repeat with equal total weight on each length direction, discarding length ties in this secondary check. This is a descriptive check on reply length. Length can be a marker of the response's content and the data collection procedure.

These are CPU replays using the same released preferences. No new inference, live human audit or original held-out access.
