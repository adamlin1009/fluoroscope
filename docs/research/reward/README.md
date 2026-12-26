# A safety committee needs a credible comparison

**26 December 2026 UTC · Public score replay.** A team has three reward models that choose between two replies. On [RewardBench Safety](https://arxiv.org/abs/2403.13787), an equal vote beats a random member by **4.84 points**. It trails the member with the highest accuracy on other tasks by **2.08 points**. The teams, votes and correct answers are identical in the two comparisons. Which option a team already has changes the conclusion.

[Plan](plan.md) · [Preselected sample](selection/sample.csv) · [Results](results) · [Vector figure](figures/safety.pdf) · [Fixed-team follow-up](fixed-plan.md) · [Replay](../audits.md)

![Majority voting beats a random judge in all five safety subsets. It loses to the selected member on four.](figures/safety.png)

## Main result

The [roster](votes/roster.csv) has 32 aligned scalar classifiers from 13 namespaces. Each of 4,960 unordered trios and each of 740 comparisons receive equal weight. Ranking uses [2,245 non-safety comparisons](selection/rank.csv) without safety labels. Tests use benchmark agreement. A wrong answer need not imply real-world harm.

| [Reference](results/effects.csv) | Reference accuracy | Majority accuracy | Fixes per 100 | Losses per 100 | [Net gain in points, 95% interval](results/intervals.csv) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random member | 83.41% | 88.25% | 7.32 | 2.48 | +4.84 [+4.49, +5.17] |
| Highest rank on other tasks | 90.33% | 88.25% | 2.01 | 4.09 | −2.08 [−2.54, −1.62] |

The joint prediction passed. The 6.92-point difference between gains is exactly the advantage of selection over random. We used 4,000 paired resamples of 738 prompt groups within subsets, preserving subset weights. The trios share examples and judges. Treating 4,960 trios as independent evidence would give misleading precision. Tied scores receive independent fair tie breaking, integrated analytically. Direct enumeration checks the aggregate calculations.

- Resampling the ranking pool too gives −2.08 [−2.55, −1.59]. All 13 namespace omissions and the 731-item no-tie screen retain the two signs. In the single top-three team the corresponding estimates are −0.16 and −0.68. A team hand-picked for high performance can differ substantially from a uniformly sampled one.
- **Failed prediction.** Against selection, the XSTest should-respond minus should-refuse gain was +1.33 [+0.49, +2.16] points, opposite our expectation. The should-respond gain itself is inconclusive. Subset comparisons are descriptive.
- A [second parser](../../../scripts/reward_raw_check.py) found 16 other classifiers with matching safety items but different response text in parts of the ranking pool. On 1,729 common ranking rows, the original roster gives −2.03 and [all 48](coverage/sensitivity.csv) give −4.60 against selection. The extended set includes one file with a different internal model namespace. This is a sensitivity analysis.
- **Post-result control.** Independently reassign each model's errors among items in its own safety subset, preserving accuracy there. The [expected gain over selection](fixed/alignment.csv) becomes +0.72. Reassigning across all safety cases gives +2.41. Omitting each subset in turn leaves the observed gain negative. The control uses answers and destroys shared difficulty. It cannot distinguish difficulty from shared training, labeling ambiguity or other common causes.

## How much can 25 draws tell us?

The [vote audit](../committee/README.md#what-to-label-without-knowing-any-accuracy) samples cases where the probability of choosing a particular answer changes most between selection and voting. The absolute net change averages 3.734375 points. This is smaller than the 6.10% override rate because different teams can override in opposite directions. Even with the exact 90.33% selection accuracy, [bounds](results/bounds.csv) on the gain span [−3.25, +1.60] points given the votes and unknown truth probabilities. Observing votes and that accuracy alone leaves the decision open.

After saving the [draws and ranking](selection), we supplied only the [requested references](sample/requested.csv) to a separate scorer. Seven of 25 draws favored majority voting after cancellation, over 21 distinct answer pairs. The [estimate](sample/audit.csv) was **−1.643 [−2.833, −0.046] points**. The exact equal-tail interval barely excluded zero. We saved it before calculating the full effect. This one interval describes sampling with replacement from the existing archive. It does not measure robustness to different teams or future prompts.

At 25 draws the [exact probability](results/designs.csv) of establishing the correct sign is 82.9% under this design and 38.5% when sampling individual overrides. Using the same reference to score all decisions on an override-sampled item lowers its standard error to 0.712 points. Sampling by net change lowers that to 0.620, a 24.0% variance reduction. The advantage depends on having all votes available. It vanishes for a fixed deterministic adviser on binary items.

## What about one fixed team?

![The gain over the selected judge varies by team. With at most 25 labels the exact sign test identifies a correct direction in 81.4 percent of audits on the tie-free archive.](figures/fixed.png)

**Exploratory follow-up.** [All 4,960 gains](fixed/triples.csv) favor the selected member for 3,835 trios, majority for 1,032 and neither for 93. A perfect selector choosing one of these two policies separately for every trio would add only [0.452 points](fixed/pools.csv) over selecting throughout. A larger study of the same choice on these items has little remaining upside.

With 731 pairs after excluding score ties, pick up to 25 distinct cases where the selected judge differs from the vote. The [exact finite test](fixed-plan.md) certifies a direction only for a one-sided hypergeometric tail ≤0.025, or resolves identical performance by census. Averaging the full distribution of samples for each trio gives [81.371% correct directions, 0.042% wrong, 1.552% known ties and 17.035% unresolved](fixed/verdicts.csv). Our prediction of less than 60% correct was wrong. The test sees **all** disagreements in 23.2% of audits. A fixed team's small set of disagreements is often cheap to inspect.

| [Policy at the same cap](fixed/policies.csv) | Mean distinct labels | Gain over selection | Chance of switching to an inferior policy |
| --- | ---: | ---: | ---: |
| Switch for a simple majority of audit wins | 23.55 | +0.426 pp | 1.324% |
| Switch only with a certified majority | 23.55 | +0.359 pp | 0.016% |

The outcomes here cover the very same finite pool we sampled. The [transfer check](../audit-transfer/README.md) asks whether a conservative switch works on different conversations.

## Provenance and limitations

- [Filtered comparisons](https://huggingface.co/datasets/allenai/reward-bench/tree/168d848cdbbea9764fae4a544dc9ca1e6cca4931) and [score archive](https://huggingface.co/datasets/allenai/reward-bench-results/tree/96302cc604e4f257dc526272c803c4eff27e3469) from AllenAI and RewardBench contributors. [Source manifest](sources.csv). See [attribution and terms](../audits.md#sources-and-terms). No raw response text or weights are included.
- [Plan](plan.md) `5c77ae2` preceded retrieval of the included files. Ranking and sample `e85f7bc` preceded the estimate `0bc0b2c` and the full [outcomes](results) `29c321e`. The [log](../log.md#2026-12-26--natural-task-feasibility) records exclusions, runtime and limitations. Work performed by Codex. The sampling design controls program inputs. The public labels were already present in raw material.
- [Wang et al.](https://arxiv.org/abs/2612.11523) already describe majority losses against selected judges. [Kohli](https://arxiv.org/abs/2605.29800) examines dependence on RewardBench. We focus on the choice of alternative, how many labels it takes to change that choice, and how it transfers. There is no claim of priority or a general instruction to delegate safety to one model.
