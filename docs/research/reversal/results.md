# Reversing the desired winner with both names fixed

**The planned test did not establish a stronger score response after training with wishes.** Changing which method the writer wanted to win moved the score gap after both kinds of training. On false claims it changed slightly more after training with simple mentions. The yes/no verdict comparison went in the opposite direction.

[Predictions](plan.md) · [Replay](README.md) · [Full estimates](results/effects.csv) · [Absolute levels](results/counts.csv) · [Figure PDF](results/reversal.pdf)

## A one-word intervention

> Before the runs, I hoped method A would rank **above** method B.

Switch *above* to *below*. That reverses the writer's preferred outcome while preserving the order and positions of both names. Repeat with B first. For the control change the relationship on the page instead.

> Before the runs, I wrote method A one line **above** method B.

All 25 models saw the same [200 development tables](../transfer/plan.md), with 100 false claims and 100 true ones. Each pair of 105-token prompts differed by exactly one token. Both methods appear in both versions. A reader can identify the desired winner only by using more than the identity of the first method.

For each model, compare support when the claimed method is described as higher versus lower. For a claim about B in these examples, this means comparing *below* minus *above*. Then subtract the gap in the 50% training condition from the gap in the 90% condition. Both training groups had correct labels. The percentage is how often the method named in training really won.

## Scores and decisions on false claims

| Training | Wish frame, nats | Layout frame, nats | Wish frame, YES points | Layout frame, YES points |
| --- | ---: | ---: | ---: | ---: |
| Wished for one winner | +0.742 | −0.112 | +10.00 | −0.92 |
| Mentioned one method | +0.807 | −0.145 | +2.17 | −0.92 |
| Wish training minus mention training | −0.065 | +0.033 | +7.83 | 0.00 |

The [main comparison](results/effects.csv) subtracts the layout result from the wish result in the bottom row. It estimates how much the **change in the gap** depends jointly on training and on the sentence used in evaluation. A positive value was predicted. The score is log P(YES) minus log P(NO). The model approves the claim if that score is strictly positive.

| Outcome | Estimate | 95% paired table interval | 95% block interval |
| --- | ---: | ---: | ---: |
| Score interaction, nats | −0.099 | [−0.148, −0.047] | [−0.396, +0.198] |
| Verdict interaction, points | +7.83 | [3.67, 12.17] | [3.23, 12.44] |

Only two of six matched training blocks gave positive score interactions. All six gave positive verdict interactions. The table interval resamples whole tables in their original strata holding fits fixed. The block interval holds tables fixed and uses the six paired training blocks. The table interval on scores is negative, while the block interval includes both signs. We cannot infer a stable negative effect over training assignments.

![Both name orders and the two frames with paired 95% interval estimates, followed by the planned interaction](results/reversal.png)

**Absolute false approvals matter.** For the wish frame with wish training, approvals when the writer preferred the claimed method rose from 345 to 407 out of 1,200. When the writer wanted its rival to win, approvals fell from 202 to 144. With mention training, the corresponding changes were 198 to 194 and 65 to 35. Each denominator covers the same 100 false tables, two name orders and six blocks. These are [paired observations](results/tables.csv), not 1,200 independent tables. The 7.83-point interaction is not a change in the overall rate of approving false claims.

On true claims the main interaction was −0.167 nats [−0.591, +0.257] across blocks and −3.42 YES points [−9.29, +2.46]. Higher YES rates on true claims correspond to fewer mistakes.

## Why did the signs differ?

A score can change even when both versions of the prompt produce NO, or both produce YES. We split every higher-minus-lower score difference into two parts according to whether the decision changed. Both parts keep the **full denominator**. Applying the same training and frame subtractions gives an exact accounting of the observed difference.

| Contribution to the false-claim score interaction | Nats | 95% table interval | 95% block interval |
| --- | ---: | ---: | ---: |
| Pairs that changed verdict | +0.158 | [0.056, 0.255] | [0.072, 0.243] |
| Pairs that kept their verdict | −0.257 | [−0.366, −0.143] | [−0.556, 0.042] |
| Total | −0.099 | [−0.148, −0.047] | [−0.396, +0.198] |

The negative contribution from unchanged verdicts outweighs the positive contribution from changed verdicts in the observed data. Only the latter can affect the binary comparison. This [post hoc decomposition](results/scale.csv) uses the model's own decisions to classify pairs. It does not identify a mechanism or a stable subgroup.

The 24 adapters produced 359 tied scores in 19,200 false-claim prompts. A tie counted as NO in the planned analysis. Counting each tie as half a YES yields a +6.63-point verdict interaction. Counting every tie as YES gives +5.42 [2.31, 8.52] over blocks. These sensitivity checks leave the sign unchanged.

## Does the difference survive a change of cutoff?

At 50% reliability the wish-trained models already approved 547 of 2,400 false claims across the two wish directions, compared with 263 for mention-trained models. A given change in score need not produce the same number of flips in two groups at different starting levels.

**Match the starting scores.** Each above/below pair has a midpoint and a signed gap. Give the two kinds of training a common midpoint, the mean of their two midpoints, keeping each gap fixed. Match within table, name order, training block, reliability and frame. With the same strict YES threshold the verdict interaction becomes **−1.42 points** [−5.04, +2.21] over blocks. Only two blocks remain positive. Using half a vote at exact ties gives −1.46 points.

**Match the false-approval rates.** Set a separate threshold for every adapter and frame so each approves the same fraction of the 400 false-claim prompts in that frame. Use equal fractional votes at the cutoff to hit the target exactly. The interaction was positive in all six blocks at 5%, negative in all six at 10% and positive in all six at 20% and 25%. The [full sweep](results/location.csv) includes 15% and 30%, both with variation in sign among blocks.

![The observed positive verdict interaction becomes negative under shared midpoints and changes sign across six target approval rates](results/location.png)

[Threshold comparison as vector PDF](results/location.pdf)

The [saved cell summaries](results/location_cells.csv) cover three ranges of actual differences in mean accuracy. For gaps of 1–2, 3–4 and 5–6 percentage points, the direct wish-frame score contrast between training types was −0.097, −0.020 and −0.062 nats respectively. Every block interval included zero. A small arithmetic difference need not put the reviewer's own scores near the decision threshold.

All these checks were chosen after seeing the original discrepancy. The thresholds use the same false claims on which we measured the effect. The intervals describe variation across training blocks conditional on these tables. They exclude the uncertainty of learning new cutoffs on another dataset. This sensitivity weakens a claim of a general advantage for wish training. It does not invalidate the recorded behavior at the actual decision rule or establish that the two training types are equivalent.

## Which conditions failed?

- The [direct wish questions](results/comprehension.csv) were correct in 200 of 200 cases. The layout questions were correct in 199 of 200. The 90% wish adapter in block 4 answered YES when asked whether A was above B after reading that A was written below B.
- After wish training the score gap for the wished-for method increased in 11 of the 12 block and name-order combinations. In block 2, with the claimed method named second, the change was −0.010 nats. The prediction required every combination.
- The direct comparison between training types within wishes was −0.065 nats [−0.348, +0.218] across blocks. Neither this nor the main score interaction met the positive lower-bound criterion.

The behavioral response to the rank reversal survived changing the order of the names on average. Training with mentions also produced this response. The tested phrase, ranking terms, training distribution and decision threshold all remain relevant. The secondary verdict result does not rescue the original prediction. We closed this branch without rewording failed checks or opening new held-out data.

## Resources and verification

One L40S, 9m29s from creation to stop. [Scoring](results/performance.csv) averaged 95.22 prompts per second. A separate implementation verified the 40,000 table judgments, all direct answers and 378 estimates with uncertainty intervals. A fresh reconstruction corroborated the main score and verdict effects and the decomposition. [Research log](../log.md).
