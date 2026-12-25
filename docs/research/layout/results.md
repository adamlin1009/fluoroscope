# Moving the same evidence changed verdicts on conflicting tables

**Prospective development replication · 24 December 2026 UTC.** When different methods won the two benchmarks, changing the layout alone changed the forced YES/NO verdict at least once in **629 of 768 groups for Qwen3-8B** and **494 of 768 for Gemma 2 9B IT**. When the same method won both benchmarks, the corresponding counts were 65 and 40. Llama 3.1 8B Instruct showed the opposite difference and failed the planned agreement control.

[Protocol committed before scoring](plan.md) · [Replay](README.md) · [Trials](results/trials.csv) · [Counts](results/counts.csv) · [All intervals](results/effects.csv) · [Vector figure](results/layout.pdf)

## Two different tests of evidence use

Each claim asked which method performed better on one specified benchmark. The same four numbers appeared in every variant of a family. In the **layout test** we moved each label with its values. This kept the claim, evidence and correct answer unchanged. Each group contained all four combinations of row and column order with the same introductory sentence. Any disagreement among the four forced choices counted once. The 768 groups in each condition came from 64 numerical families, three introductions, two winner patterns and two assignments of numerical pairs to benchmarks.

In the **ranking test** we left the grid in place and swapped only the two benchmark labels. When different methods won the two columns, this reversed the truth of the claim. We compared log P(YES) minus log P(NO) between the true and false version. The true version scored one point if its margin was higher and half a point for a tie. A higher margin can still leave both verdicts at NO.

![Ranking credit by claimed row and winning column, with paired verdict changes across four layouts. Llama failed the agreement control.](results/layout.png)

## Prospective ranking prediction

The [pilot](../selection/results.md#exploratory-layout-check) suggested a left-side advantage when the claimed method appeared first. Here every family appeared in both rows. First and second describe the position of the claimed method. Left and right indicate the column it won. Each cell contains 384 true–false pairs.

| Checkpoint | First left | First right | Second left | Second right | First left minus right, pp [95%] | Interaction, pp [95%] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 98.18% | 15.23% | 82.81% | 100% | +82.94 [80.08, 85.68] | +100.13 [97.01, 103.26] |
| Gemma 2 9B IT | 89.32% | 72.66% | 59.38% | 97.40% | +16.67 [13.02, 20.31] | +54.69 [50.00, 59.38] |
| Llama 3.1 8B Instruct | 97.40% | 25.52% | 12.63% | 100% | +71.88 [68.23, 75.52] | +159.24 [153.26, 164.84] |

The interaction subtracts the second-row left advantage from the first-row left advantage. Its possible range is −200 to +200 percentage points. Both planned lower bounds were positive for **all three checkpoints**. The magnitude and which layout performed worst varied. In particular, Gemma's weakest ranking occurred with the claimed method second and winning on the left. All three models showed better ranking on the first-left and second-right diagonal than on the other diagonal. A model could favor the target appearing on the left for the first row and on the right for the second row without comparing the numbers correctly. The ranking test alone cannot distinguish that rule from a failure to select the requested result.

## Changes in actual verdicts

| Checkpoint | Any change on conflicts [95%] | Any change on agreements [95%] | Difference, pp [95%] | Conflict accuracy | Agreement accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 81.90% [79.69, 83.99] | 8.46% [6.77, 10.42] | +73.44 [70.05, 76.56] | 68.33% | 97.27% |
| Gemma 2 9B IT | 64.32% [60.16, 68.36] | 5.21% [3.65, 6.77] | +59.11 [54.69, 63.41] | 59.02% | 98.60% |
| Llama 3.1 8B Instruct | 12.76% [11.33, 14.32] | 21.35% [19.40, 23.18] | −8.59 [−10.94, −6.12] | 53.52% | **57.19%** |

**Llama failed the 80% agreement check.** On agreements it rejected every false claim and 1,315 of 1,536 true claims. On conflicts it approved only 114 of 3,072 claims, including three false ones. It was consistently wrong on 289 of 768 conflict groups. Its low flip rate provides little assurance of reliable decisions. We retained it as planned and did not change its prompt or threshold.

A group can have multiple changing edges. The following counts compare exactly one change at a time. Each column of counts has denominator **1,536 per row**. A false approval is YES on a false claim. A true rejection is NO on a true claim.

| Checkpoint | Benchmarks | Row changes | Column changes | False approvals | True rejections |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen | Conflict | 487 | 817 | 380 | 593 |
| Qwen | Agreement | 74 | 72 | 7 | 77 |
| Gemma | Conflict | 405 | 663 | 877 | 382 |
| Gemma | Agreement | 43 | 43 | 31 | 12 |
| Llama | Conflict | 112 | 112 | 3 | 1,425 |
| Llama | Agreement | 191 | 203 | 0 | 1,315 |

For example, a single column swap changed Qwen's forced choice on 53.19% of conflict edges, compared with 81.90% of groups showing any change across four layouts. The latter describes variation across all four versions. It cannot be used as the chance that one arbitrary edit changes the answer.

All highest-scoring tokens belonged to the two answer choices. Qwen, Gemma and Llama had 18, 16 and 56 exact zero margins respectively, counted as NO. The paired ranking scores tied 15, zero and one times. [Counts by introduction](results/by_cue.csv) include both names and the neutral opening. Even under the neutral opening, 180 of 256 Qwen and 161 of 256 Gemma conflict groups changed verdict.

## Scope and verification

The [checkpoint manifest](models.json) specifies one unadapted checkpoint per family. Gemma and Llama used Unsloth distributions. All three used native chat templates, BF16 computation, a common forced-choice scoring rule and batches of eight. Qwen thinking was disabled. These are next-token decisions on one synthetic template. There was no adapter training or access to the original held-out endpoint. The comparison establishes a pre-existing layout sensitivity on these inputs. It does not establish a general training effect, an internal mechanism or the success rate of an editor acting without model feedback.

Intervals use 10,000 paired bootstrap draws of whole numerical families within four claimed-method × target strata, conditional on the checkpoints, templates and inference configuration. They describe variation across families and do not provide simultaneous coverage. An independent implementation reconstructed the layout groups and header pairs from the literal prompts. It matched all 45 means and 90 interval limits to within 3 × 10⁻¹⁶. The [raw-score receipt](results/complete.json), [environment](results/summary.json) and [timings](results/performance.csv) support the replay. The single L40S worker took 264.41 seconds including verification and loading, of which 173.85 seconds were scoring. Peak GPU tensor memory was 17.30 GiB.

[Exploratory direction of the swaps](direction.md) · [Exploratory winner edits on the saved scores](rules.md) · [Decision](../decisions.md#after-the-three-checkpoint-layout-test) · [Research log](../log.md#2026-12-24--cross-family-layout-replication)
