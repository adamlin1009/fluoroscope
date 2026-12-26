# Can we tell when a majority helps?

**Exploratory follow-up, 26 December 2026 UTC.** We have seen the [primary results](results/intervals.csv) and know both pooled gains. The homogeneous error formula is incompatible with the observed votes. We will assess what the **complete** matrix can establish and what it costs to check the answer with labels. No fresh benchmark or human audit is implied.

## Target

Reuse the two trial-zero complete panels in the [committee plan](plan.md) unchanged. Each item has one unknown binary truth. Compare one uniformly random adviser to a uniformly random three-way majority drawn from the same models without replacement. The adviser has a vote in the majority. Average over the full portfolio on each item. This question concerns expected accuracy under that allocation. Keep the fixed-adviser case as a negative control. No class reassignment.

Write r for the fraction voting YES on an item and t for the probability of a YES majority in a random triple. The signed change in positive probability is Δ = t − r. If Y is 1 for YES and 0 for NO, the accuracy gain is G = mean[Δ(2Y−1)]. All quantities here are fractions. Let d be the chance that the majority overturns the original answer, and L = mean |Δ|. Opposite overrides on a single item cancel in Δ. For a fixed adviser, all overrides on an item point the same way, giving L = d.

## What information is needed?

1. No labels or known accuracies. Use the range [−L, L]. Compare with the looser [−d, d]. These are possible effects given information, not sampling uncertainty.
2. Reveal only the exact accuracy q of the random adviser on this panel. Optimize G over each item's conditional probability of truth in [0,1], with mean[(2r−1)(2Y−1)] = 2q−1. Check the linear program by filling the available mass in order of |Δ| / |2r−1|. Tied rows contribute zero.
3. Replace that equality with each individual adviser's accuracy, either exactly or allowing absolute errors of 1, 2 or 5 percentage points in each direction. Use the same unknown truths for every model, with no independence assumption. The exact aggregate accuracies come from the panel's labels. This is a favorable information benchmark, not something available without labels. The tolerances are sensitivity scenarios centered on true rates. They have no confidence interpretation.
4. Check every endpoint for feasibility and against the dual objective. Verify nesting, the labeled gain, and invariance to label renaming on examples. Report impossible inputs as errors. We allow probability mixtures of truth on each row, not an integer relabeling of these exact texts. No access to text in the optimization.

**Prediction before calculating.** Mean accuracy alone will fail to certify positive gain in at least one panel, even with all votes. Exact individual accuracies should help. Test whether the lower bound stays above zero for both when allowing two points of error. Treat any failure as a practical limitation. Do not tune the tolerances.

## Paying for trusted labels

Use **no known marginal accuracies** here. The votes and the sampling probabilities must be available before querying any labels. Compare four prespecified designs per independent draw with replacement from the fixed panel.

- Uniform items, using all votes on the labeled item.
- Uniform override events, scoring only the sampled decision as helpful or harmful. This is a common alternative when only individual interventions are logged.
- The same distribution of items as in the override design, scoring **all** decisions on that item. This is the stronger control for simply doing more averaging.
- Items with probability proportional to |Δ|, scoring the sign of Δ against the truth and scaling by L.

For the item designs use inverse selection probability divided by panel size to recover G. Compare exact variances per draw and expected unique labels at 10, 25, 50, 100 and 200 draws. For the two designs with constant absolute contribution, compute exact chances of resolving the true sign under a two-sided 5% equal-tail binomial test at each fixed budget. These are separate scenarios. No sequential stopping. If the effect is zero, there is no true direction to detect.

**Prediction.** Sampling by |Δ| will at least halve variance relative to spending the same draw on an override event in both tasks. Require at least a 20% reduction versus using all decisions on override-sampled items to call the extra reweighting materially helpful on these panels. Show uniform-item comparisons as well. Verify that with a fixed adviser no such event-to-item improvement is possible. This tests a practical threshold selected for this follow-up. There are no human label costs to estimate from the archive.

## Checks and scope

Check the target by enumerating tiny panels. Compare to both original gains and override rates. Keep estimation code independent of truth except for explicit accuracy summaries, then validate the calculations with all the labels. Preserve the complete table of results including negative comparisons. Conditional label-draw variance does not measure generalization to other items or portfolios. The design requires a full vote matrix, so it may be uneconomic when model calls dominate labeling costs. Cost here is seconds of CPU time and no new model calls.

[Previous work](../literature.md#committees-and-correlated-errors) covers worst-case ensemble analysis, active evaluation and disagreement sampling. The intended contribution is the comparison of available information and label designs for this decision, without treating independent errors or a new estimator as a discovery.
