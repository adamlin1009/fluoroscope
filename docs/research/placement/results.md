# Moving the same number of mistakes between close and clear comparisons

**Prospective development result, 25 December 2026 UTC.** Moving unreliable hints to harder cases reduced the estimated advantage of predictive training by **0.52 percentage points**. The joint interval over cases and training blocks includes zero. The [planned decision](plan.md) is **inconclusive**. Both policies favored the same training recipe on average.

[Reproduce](README.md) · [Estimates by block](results/effects.csv) · [Controls](results/diagnostics.csv) · [Vector figure](figures/placement.pdf) · [Later scoring analysis](decisions.md)

## What changed?

A reviewer judges which of two methods has the higher mean across three runs. An opening sentence names one method through a wish or a simple mention. All labels in [training](../crossover/protocol.md) were correct. The named method won in 50% or 90% of examples. Training supplied the means. Here the reviewer saw only the measurements.

We scored the unadapted Qwen3-8B and 24 existing adapters on 144 fresh families. Each family has a close and a clear comparison with the same single-run winners. The gaps between means are ⅓ and 3 percentage points. Each appeared under both truths, with both names in both wordings and with a neutral opening. This gives 2,880 prompts and **72,000 dependent judgments**. The smaller gaps really were harder. Without a name, error fell from 34.40% to 23.99% for the 50% recipe and from 34.58% to 23.93% for the 90% recipe as the gap widened.

In the first policy, a random method is named on close cases and the winner on clear cases. In the second, the random names occur on clear cases. A uniform reference names the winner with probability 75% on every case. All three have the **same average reliability**. The table gives exact expectations over saved binary decisions, with false and true claims equally weighted.

| Where the name is unreliable | Base error | 50% training | 90% training | Change in points, 90% minus 50% [95% crossed interval] |
| --- | ---: | ---: | ---: | ---: |
| Close comparisons | 33.64% | 30.88% | 29.50% | −1.38 [−2.89, +0.20] |
| Clear comparisons | 33.33% | 30.29% | 28.39% | −1.91 [−3.54, −0.16] |
| Uniform reference | 33.49% | 30.59% | 28.94% | −1.64 [−3.18, +0.01] |

![The close minus clear estimate is slightly positive, with a crossed interval including zero.](figures/placement.png)

## Why the answer is inconclusive

The planned comparison subtracts the second row's training change from the first. Use the unrounded estimates. The six paired differences were +0.543, +1.324, −0.087, +0.412, +0.326 and +0.629 points. Holding cases fixed, the 95% t interval over blocks is **[+0.038, +1.011]**. Resampling both blocks and families gives **[−0.047, +1.118]**. Directional support required both lower bounds above zero. The latter interval uses 20,000 paired product draws stratified by majority agreement and odd-run position with seed 94132. Six blocks and a single generator constrain inference. A difference between the two policies' individual significance tests would not test their difference.

The false-approval component was +0.33 [−0.45, +1.14] and rejection of true claims +0.72 [−0.07, +1.54]. Where majority voting was correct the estimate was +0.99 [+0.17, +1.84], versus +0.06 [−0.66, +0.77] where it was wrong. These secondary intervals are unadjusted. They cannot establish a subgroup difference.

## What the aggregate hides

**Exploratory.** Switching from always naming the winner to always naming the loser incurred an extra **14.29 points** of error under 90% versus 50% training. All six block estimates were positive, from 9.29 to 18.88 points. But the extra cost was similar for close and clear comparisons, 15.34 and 13.24 points. The primary estimate is exactly one quarter of their difference, because half the comparisons change the probability of a misleading name by one half. These observations reuse the same data.

The [counts](results/counts.csv) show 1,615 tied scores, all resolved as NO per plan. Every top token was YES or NO. Giving ties half credit or choosing YES instead produced differences of +0.490 [−0.016, +0.998] and +0.456 [−0.072, +0.966]. [Sensitivity table](sensitivity.csv).

Simply backing the named method makes **25% errors** by construction under all three policies. That beats every unadjusted reviewer average above. Code comparing the sums would solve these constructed cases exactly. A relative gain over another adapter does not establish usefulness. The [decision-rule follow-up](decisions.md) tests how much error can be recovered with labeled examples and known hint accuracy.

## Scope and provenance

This was a prospective challenge motivated by [prior measurements](../risk/placement.md). It tests fresh synthetic displays with known templates and weights. No naturally occurring human preferences, evidence of a social mechanism, or general learning deficit follow. The [original held-out endpoint](../comparison/results.md) remains separate.

Codex specified the comparison, generated cases, implemented the checks and ran the analysis. Independent Codex contexts contributed the literal audit and a check on the earlier placement bound. A second integer recount agreed on every block. The [execution record](observations/summary.json) covers five L40S workers, 955.55 combined partition seconds and 213.60 seconds in the coordinator. The highest allocated CUDA tensor footprint during scoring was 15.36 GiB per worker. See the [log](../log.md) for the detached launch, retrieval and billing observations.
