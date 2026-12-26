# When should the lone dissenter decide?

**Three judges · 25 labeled disagreements · 26 December 2026 UTC.** On a public human preference task, a team that learned which individual to trust or whether to vote did better than one that learned a separate exception for every possible dissenter. A new test with [five judges](../monotone/README.md) asks whether this extends beyond trios.

[Protocol](plan.md) · [Reasoning and proof](math.md) · [Sampling plans](decisions/allocations.csv) · [Analysis tables](results) · [Follow-up checks](checks-plan.md) · [Reproduce](../audits.md)

## The decision

Imagine a trio evaluating two summaries. On a split, one judge prefers a different summary. Should that judge prevail? For three identifiable judges we can specify yes or no separately for each possible dissenter. That gives **eight** deterministic rules which respect unanimity and treat the two answer names symmetrically.

Just **four** are monotone. If a judge changes its vote in favor of the winning answer, that answer must still win. The four options are always using the majority or always choosing one particular judge. In particular, a choice to trust one particular dissenter on every split it faces equals choosing that judge on every item. The [math note](math.md) derives this interpretation after the initial analysis.

We learned each policy from the same 25 labels for a given trio. For each dissent pattern we took a simple random sample without replacement. Before observing which side won, we chose sample counts to minimize the worst possible expected number of mistakes **beyond the eight-rule oracle on the pilot pool**, among fixed allocations using the specified decision rule. This gives the more flexible procedure a design built for its own objective. For all four or eight choices we accounted for the size of each disagreement group. We integrated over every possible audit result using finite-population probabilities. Trio estimates are dependent because the same cases appear in every trio.

## Primary result

![The procedure that can accept multiple dissenters loses to the restricted procedure on summaries and helpfulness. The harmlessness comparison has a range spanning zero.](figures/exceptions.png)

[Vector PDF](figures/exceptions.pdf) · [Agreements](results/estimates.csv) · [Paired intervals](results/intervals.csv) · [Recomputed pilots](checks/joint.csv)

On summaries, average agreement was **62.743% for eight choices and 63.379% for four**. The planned eight-minus-four comparison was **−0.636 percentage points** with a 95% interval of **[−0.702, −0.572]**. The prediction was supported on this archive. Choosing a single member from the same audit scored 63.222%, ordinary majority 61.528%, and using the member ranked highest on an earlier task 56.743%. Even the better four-choice procedure underperformed majority in expectation for 119 of 286 trios.

The primary interval resamples 2,755 source documents as clusters, keeping each comparison paired across judges. The pilot distribution and 13-model roster stay fixed. Repeating the complete fitting step across 4,000 resampled pairs of pilot and evaluation pools gave a sensitivity range of [−0.725, −0.525] pp. It includes reallocation of label counts. There is no population model for the choice of judges.

The same procedure on the previously used [Anthropic panels](../audit-transfer/README.md) gave −0.098 [−0.282, +0.085] pp on harmlessness and −0.404 [−0.446, −0.364] pp on helpfulness. Both are exploratory. Near-chance agreement on the harmlessness panel makes it a poor basis for safety conclusions.

## What happened on the same 25 labels?

The [exact joint enumeration](checks/decisions.csv) gives the following frequencies over uniformly chosen trios and their audit designs on summaries.

| Eight choices compared with four | Frequency |
| --- | ---: |
| Identical rule | 73.41% |
| Different rule with higher agreement | 7.55% |
| Different rule with lower agreement | 18.97% |
| Different rule with equal agreement | 0.06% |

The extra exceptions added 0.196 points on balance from helpful exceptions and lost 0.832 points from harmful ones. We can explain the narrow opportunity mathematically. The best eight-rule decision on a fixed evaluation panel can improve on the best four-rule decision only when **at least two individual judges beat the majority**. This happened in [23 of 286 trios](results/summary.csv). Knowing every evaluation answer would increase the ceiling by only 0.064 points. With every pilot disagreement labeled instead of 25, the exploratory eight-minus-four estimate turned slightly positive at +0.062 points. This comparison provides evidence about sample size on a particular distribution.

## Does allocation explain the result?

![Expected accuracy under different allocations and label counts on summaries, harmlessness and helpfulness.](figures/labels.png)

[Vector PDF](figures/labels.pdf) · [Budget and allocation rows](results/estimates.csv)

- At 25 labels the eight-minus-four gap on summaries remained negative with uniform sampling (−0.681 pp), proportional allocation (−0.661) and balanced counts (−0.563).
- Under the optimized allocation, giving the majority every exact training tie made no difference at 25 labels. Switching to this tie rule changed outcomes for other allocations.
- The optimized allocation raised eight-choice agreement by 0.151 points over uniform sampling at 25 labels. This advantage is small relative to the cost of fitting extra exceptions. At five labels it scored 0.846 points below the untrained majority. Worst-case guarantees on a fixed pilot need not imply better decisions elsewhere.

## Which claims depend on the roster?

One member, OpenAssistant’s DeBERTa reward model, scored [77.06% on summaries](checks/judges.csv) despite a low cross-task rank. Its [model card](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-large-v2) lists training on summaries from the same data source. That could make selection unusually useful. We have no basis to exclude exposure to evaluation items in model development.

[Omitting this member](checks/robustness.csv) reduced the gain of four over majority from +1.851 to +0.371 points. The eight-minus-four comparison stayed negative at −0.645. For trios from distinct namespaces the latter gap was −0.566, but four versus one became −0.015. The small advantage of mixing majority and selection is sensitive to composition. The direction of the main comparison was unchanged on leaving out any one model or namespace.

## Data and checks

- [Published human preferences](https://arxiv.org/abs/2009.01325) via AllenAI’s `summarize` conversion and [archived reward scores](sources.csv). The [matching report](votes/coverage.csv) has 9,000 comparisons, 8,351 distinct article and unordered-answer pairs, 13 models and six namespaces. For duplicates we retained the smallest ID. Whole source texts were assigned together. We excluded 41 pilot items with any tied score. The pilot has 2,731 rows from 1,372 sources. Evaluation uses 5,579 rows from 2,755 sources with expected credit for independently broken ties.
- [Direct replay](provenance/direct.csv) compared 108,030 item-by-model judgments without digest-based answer orientation. [Repeated labels](provenance/repeats.csv) sometimes disagree. Excluding the 103 conflicting evaluation pairs gave −0.648 pp. Restricting to singly observed pairs gave −0.642. Dropping tied evaluation votes gave −0.635. The references are recorded preferences and can be noisy.
- The [plan](plan.md) (`dd93583`), label-blind allocation (`9870878`) and pilot-only action probabilities (`c02075c`) preceded the main estimate (`b918c17`). [Follow-up analyses](checks-plan.md) and the structural explanation were added after it. The investigator had access to the public files. This was an AI-assisted development comparison without independent registration or external review. See the [record](../log.md#2026-12-26--natural-task-feasibility) and [sources and terms](../audits.md#sources-and-terms).
