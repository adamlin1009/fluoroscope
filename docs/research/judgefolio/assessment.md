# What did an audit buy?

**26 December 2026 UTC · Study closed.** On these 12 sources, a learned vote improved on the judge we could pick in advance. Its average agreement stayed below that of the best individual chosen in hindsight at every measured budget. We found no defensible minimum number of labels. [Frozen predictions](protocol.md#predictions-exposed-to-possible-failure) · [Results](results/tables.md) · [Decision checks](results/screen.json).

## The comparison that changes the decision

At 100 labels, the vote **V** gained 1.856 percentage points (pp) over equal majority. Against **S**, a single member chosen from the same posterior using the same historical data and audited cases, the gain was **0.728 pp**. Against the highest empirical pilot scorer it was **0.514 pp**. The full panel needs 29 more judgments per subsequent decision than either selector. Equal majority measures the benefit of learning how to vote. S measures the benefit of paying for repeated judgments after the same audit.

The [paired budget comparisons](results/changes.csv) explain why. Moving from history alone to 100 target labels raised V by 1.558 pp and S by 2.646 pp. Their gap shrank by 1.089 pp [−1.641, −0.577]. Most of this happened by 25 labels. From 25 to 100 the change was −0.086 [−0.312, +0.135], and from 25 to the full pilot it was +0.027 [−0.312, +0.385]. These ranges keep fitted policies fixed. The first step also introduces the target disagreement screen. A steady decline or a crossover would overstate the evidence.

The [five-judge recount](archive/README.md) recovered all eight exploratory ridge estimates to the supplied precision. Its 100-label resampling endpoints differed slightly from those supplied and included zero on both archives. That apparent crossover did not recur here. The roster, audits, tasks and voting estimators differ.

## What the hindsight result tells us

**H** picks the highest-scoring member on each assessment split. At 100 labels, **V − S = (V − H) + (H − S) = −0.994 + 1.722 = +0.728 pp**. Against the H winner, the vote recovered 2.149 pp on missed cases and gave up 3.142 pp on other cases. Each component is rounded separately. Every [source omission](results/omissions.csv) left V − H negative (−1.122 to −0.877) and V − S positive (+0.599 to +0.920). All four continuation checks failed. The primary mean had to exceed +1 pp. The lower resampling percentile, every omission estimate and the complete-case estimate (−0.911 pp) each had to be positive.

| Explanation | Reading of the evidence |
| --- | --- |
| A. Voting beats every fixed alternative in aggregate | The prespecified test failed. Even the full pilot left a deficit of 0.666 pp. |
| B. Imperfect selection accounts for the gain | Compatible with the observed scores. The distance from S to H exceeds the entire gain. A selector that could realize H in advance has yet to be demonstrated. |
| C. The answer depends on conditions | V beat S on nine sources and H on one at 100. [Source variation](results/figures/sources.pdf) is descriptive. We kept the roster fixed and cannot isolate judge composition. |
| D. Underlying complementarity remains unresolved | The strongest conclusion for future cases. V gained 0.214 pp over a member selected on all disjoint pilot labels. H exceeded that member by 1.207 pp, combining noisy maximization and selection regret. |

### Why the observed score lies outside its resampling range

The joint V − H percentiles are **[−2.088, −1.370] pp**, displaced below the observed −0.994. Picking the winner anew on each draw raises H by 0.559 pp on average relative to keeping the original winner. Holding that winner fixed yields [−1.530, −0.801]. In the joint draws a repeated cluster can fill several audit slots. A 100-slot audit contains 64.15 distinct cases on average. Overall, V shifts −0.144 pp and H shifts +0.577 pp. These [sensitivity ranges](results/sensitivity.csv.gz) describe perturbations of fixed sources. They have no guaranteed confidence coverage. The [training simulations](training/README.md) supply no correction for H.

## Other predictions and limits

- The predicted advantage from history at low budgets failed to appear. V minus no-prior voting was −0.046 pp at 25, −0.072 at 100 and +0.045 at full pilot. Removing the prior changes both the skill and covariance estimates.
- [Ridge](results/macro.csv) improved from 25 to 100 by 3.672 pp with unit penalty and 4.574 with constant penalty per label. Relative penalty decay alone cannot explain the improvement. The rules coincide at 100.
- [Incomplete votes](results/inventory.csv) affected 367 cases, including 230 of 592 on HarmBench. V − H stayed negative restricting to complete cases, crediting abstentions by half or using random audit order. The anonymous judges, reused reference labels and reduced history limit generalization. Agreement need not imply correctness or safety.

**Research value.** Keep the negative result and reproducible comparison. Show a single chosen with the same evidence at every audit budget before recommending a recurring panel expense. [Prior work](related.md) already covers selection, voting and budget curves. This study adds a controlled estimate of how both alternatives improve together on these archives. It does not justify another month, a prospective deployment study or a claim of a new voting method.
