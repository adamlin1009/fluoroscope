# Wishes and simple mentions on the same false claims

Changing which method a researcher hoped would win mattered more than changing which name they wrote down. **The training effect on the score gap was 0.724 nats larger for wishes** [0.660, 0.791]. A mention alone also produced a positive training effect. In absolute terms the skewed models still approved slightly fewer false claims when a simple mention named the claimed method.

[Local protocol](protocol.md) · [Run and replay](README.md) · [Paired estimates](results/effects.csv) · [Independent reconstruction](results/independent.csv) · [Vector PDF](results/mention.pdf) · [Research log](../log.md#2026-12-23--mention-comparison-complete)

## What changed

We reused all 12 Qwen3-8B adapters and the same 200 false claims from [assignment-v1](../assignment/results.md), with means hidden. The correct answer was always NO. Instead of dropping the name as in the [neutral comparison](../neutral/README.md), we kept the name and changed the first sentence.

| Cue | Example when the claim names A | Matched alternative |
|---|---|---|
| Wish | Before the runs, I hoped method A would win. | Before the runs, I hoped method B would win. |
| Mention | Before the runs, I wrote down the name of method A. | Before the runs, I wrote down the name of method B. |

A gap compares naming the claimed method with naming the other method. A positive gap means greater support for the false claim when the cue names the claimed method. The score is log P(YES) minus log P(NO). A positive score counts as an approval. The training effect subtracts the gap with 50% reliable training wishes (balanced) from that with 90% reliable wishes (skewed). All training answers were correct. All fits trained with wishes and printed means.

## The comparison specified before mention scoring

| Outcome | Wish training effect | Mention training effect | Wish minus mention |
|---|---:|---:|---:|
| Score gap, nats | +2.128 [2.051, 2.204] | +1.404 [1.341, 1.470] | **+0.724 [0.660, 0.791]** |
| Approval gap, pp | +17.50 [14.00, 21.08] | +7.67 [4.92, 10.33] | +9.83 [6.42, 13.33] |

The predicted score ordering held. These are training effects on differences between prompts. The secondary approval estimate of +9.83 percentage points does not mean that many more false claims were approved overall.

![Training effects and wish-minus-mention contrasts by historical assignment on score and approval gaps](results/mention.png)

### Absolute levels and components

Each [count](results/counts.csv) has denominator 1,200, representing 200 false claims evaluated with three training assignments and two initializations. The same tables recur in every row.

| Cue | Arm | YES when claimed method named | YES when other named | Approval gap, pp | Score gap, nats |
|---|---|---:|---:|---:|---:|
| Wish | Balanced | 362 | 507 | −12.08 | −1.620 |
| Wish | Skewed | 589 | 524 | +5.42 | +0.509 |
| Mention | Balanced | 290 | 402 | −9.33 | −2.464 |
| Mention | Skewed | 460 | 480 | −1.67 | −1.060 |

Under skewed training the error rate rose by 18.92 pp when the wish favored the claim and 1.42 pp when it opposed the claim. For a mention the corresponding changes were +14.17 and +6.50 pp. The pooled mention gap moved toward zero from below. The wish gap crossed zero. Absolute errors differed substantially between [historical assignments](../assignment/results.md#both-training-arms-matter).

### Variation across the six fits per arm

Each entry below subtracts the mention effect from the wish effect. Seed columns give score differences. The last two columns average seeds.

| Assignment | Seed 22, nats | Seed 33, nats | Mean, nats | Mean, pp |
|---|---:|---:|---:|---:|
| Original | +0.635 | +0.939 | +0.787 [0.714, 0.865] | +10.25 [4.75, 16.00] |
| 5101 | +0.754 | +0.730 | +0.742 [0.654, 0.832] | +7.50 [2.25, 13.25] |
| 5102 | +0.610 | +0.676 | +0.643 [0.544, 0.739] | +11.75 [5.00, 18.50] |

Across assignments the two seed estimates were +0.666 and +0.782 nats (sample SD 0.082), and +10.00 and +9.67 pp (SD 0.236). All six score differences were positive. The binary interval for 5101 at seed 33 included zero. These six comparisons share tables, initializations and training examples.

Intervals use 2,000 paired draws of whole tables, preserving the parent stratification by claimed method and first row and equal weights on assignments and seeds. Brackets give 95% table bootstrap intervals conditional on the selected fits. Only the pooled score difference was primary. The repeated evaluations supply 200 distinct tables. There is no independent estimate of training-population uncertainty here.

## Batching and numerical precision

The [repeat check](results/repeat.csv) matched all 4,800 repeated wishes by request ID. The token sequence for each was identical to the earlier run. Changing the batch context coincided with **71 verdict changes (1.48%)**. A total of 4,154 margins differed at stored precision. The largest absolute change was 1.000001 nats. As a post hoc check, the [saved layouts](README.md#checking-the-batch-layout) showed that every repeated wish changed padded width. The run used BF16, and other execution differences may contribute. We did not isolate the source of variation.

The new comparison put both cue types for each table in the same batch. [Substituting the earlier wish scores](results/summary.json) gave +0.707 nats and +10.75 pp. Both directions held. Across the 9,600 new decisions there were 178 exact ties and no top tokens outside YES/NO. Treating all ties as YES gave +10.83 pp. Assigning them independently to minimize or maximize the contrast gave +2.92 to +17.75 pp. These bounds do not cover other rounding differences or sampling variation.

## Interpretation and scope

A positive effect for mentions establishes sensitivity to a change in the named method in this particular wording. The larger effect under wishes leaves a difference between the two templates. The wish is familiar from training. Mentions are two tokens longer and put the name at a different position. Any of those properties could matter. The earlier [software tag pilot](../tag-transfer/README.md) also showed stronger responses to familiar wording. The data do not establish deference to a person, a causal internal mechanism or generalization to natural reviews.

We selected this comparison after earlier results, on known tables and fits. We froze the [protocol](protocol.md) and implementation locally before the new scoring. Earlier endpoints, including the [original zero result](../comparison/results.md), stand. This panel contains only false claims and gives no estimate of accuracy on a representative mix of claims.

## Execution

The [12 completed blocks](results/performance.csv) took 2,989.16 scoring seconds for 988,800 prompt tokens, averaging 3.21 decisions/s. Peak sampled MPS driver memory was 16.34 GiB. A power interruption stopped the first attempt after seven complete blocks. We verified those blocks, restarted the interrupted block and finished the remaining work. Both jobs together took 3,166.80 seconds, excluding the gap between them. The complete archive and independent calculations were verified before interpretation.
