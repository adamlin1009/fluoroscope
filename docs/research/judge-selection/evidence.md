# What a second look at the existing audits changed

**Exploratory, 26 December 2026 UTC.** We had already seen point estimates when a reviewer asked whether 25 labels were simply too few for a voting rule. This check subtracts columns in the [existing results](../judge-ties/results/summary.csv) and pairs the [RewardBench 2](../judge-ties/sensitivity/rb2/draws.csv) and [Stanford](../judge-ties/sensitivity/shp/draws.csv) refits **within** each archive. No new model calls, pilot draws or fits.

![The regularized vote gains relative to selecting a member on both archives as labels increase.](budgets.png)

[Vector PDF](budgets.pdf) · [Numbers](paired.csv) · [Original comparison](../judge-ties/README.md#what-more-labels-changed)

At a given budget the two procedures use the same five judges, audited disagreements and evaluation cases. One selects the single most accurate member. The [ridge vote](../../../scripts/mono_rules.py) fits five weights by penalized least squares on signed ballots. It allows negative weights, preserves unanimous decisions and uses majority for near ties. The earlier [monotone fit](../monotone/README.md) maximizes agreement under different constraints. Its rule for ties favors cheap judgments in the [reanalysis](../judge-ties/plan.md). These are different algorithms.

| Difference in agreement, percentage points | RewardBench 2 | Stanford |
| --- | ---: | ---: |
| Cheapest monotone fit minus single, 25 labels | +0.006 | −0.009 |
| Cheapest monotone fit minus single, all pilot disagreements | +0.328 | −0.080 |
| Ridge minus single, 25 labels | −0.397 [−0.691, −0.191] | +0.007 [−0.491, +0.446] |
| Ridge minus single, 100 labels | +0.210 | +0.604 |
| Ridge minus single, all pilot disagreements | +0.296 [+0.091, +0.549] | +0.897 [−0.028, +1.567] |
| Change in ridge advantage, 25 to 100 | +0.606 | +0.598 |
| Change in ridge advantage, 25 to all | +0.692 [+0.479, +1.015] | +0.890 [+0.139, +1.448] |

The single judge also improves as the label budget grows. The last two rows ask whether the vote improved **more**. Even a positive change in the gap can leave the vote behind, or ahead by too little to justify consulting multiple models. The cheapest rule’s 1.45–1.48 calls **do not apply to ridge**.

The 95% ranges are descriptive percentiles of 500 joint pilot and evaluation refits per source using the [original seeds and grouping](../../../scripts/tie_joint.py). Each difference is computed inside a refit before taking percentiles. There are no matching refits here for 50 and 100. “All” averages 341 and 448 disagreements respectively, with varying sizes by team. The two archives share judges and do not establish transfer to new developers. Repeated analysis, the choice of estimator and the absence of multiplicity adjustment rule out a confirmatory interpretation.

The ridge penalty is one times the squared norm added to the **sum** of squared errors. Its relative strength falls as label count rises. More data, less relative shrinkage and the freedom to oppose some voters could all contribute. A prospective check needs to keep the relative penalty fixed in a control. Even replicated agreement gains could reflect the behavior of a noisy reference. They cannot identify a model mechanism or certify safe decisions.

## Reproduce the arithmetic and plot

```sh
f=docs/research/judge-selection
uv run --locked python "$f/paired.py" | diff -u "$f/paired.csv" -
MPLBACKEND=Agg uv run --locked python "$f/plot.py"
```

The [calculation](paired.py) checks the two previously reported paired comparisons against the stored joint tables before computing the new difference. The raw studies have a [separate source-only replay](../reviews/selection/README.md#separate-source-only-reproduction). Prior studies used AI assistance. Lead Codex performed this post hoc check after independent AI criticism.
