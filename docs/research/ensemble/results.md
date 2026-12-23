# Does averaging over every run order make the reviewer safer?

**Averaging helped on the tables that prompted the experiment and hurt on the other false claims.** On all 100 false claims the 24 adapters made 76 fewer mistakes in 9,600 judgments, a drop of 0.79 percentage points. Compared with drawing a single order uniformly, the gain was 0.14 points. None of the six matched training blocks met the [five-point target](plan.md). Averaging did more to reduce incorrect rejections of true claims.

[Reproduce](README.md) · [Per-table counts](results/tables.csv) · [All estimates](results/effects.csv) · [Block decisions](results/decision.csv) · [Vector figure](results/averaging.pdf)

## How the comparison works

The model sees three paired observations of accuracy for two methods and judges which method has the higher mean. The mean is hidden. For a fixed claim and introductory cue, we held the row order, headers and wording fixed and moved the observations through all six column orders. We used the existing [crossover](../crossover/results.md) models and 200 development tables. We reused the 61,800 [position study](../order/results.md) scores and obtained 58,200 scores on the remaining 97 tables. Neither set provides a fresh independent test of the crossover result.

Each decision normally uses one call. The six-call rule averages the six log probability differences between YES and NO. A strictly positive average yields YES. We compare it with the generator order and with the expected error of a single uniformly random order, calculated over all six choices. This expected error averages *decisions*. The proposed safeguard averages *scores before deciding*.

![Changes in both error types against each one-call baseline, with six block estimates and separate intervals over blocks and tables](results/averaging.png)

| Error | Original order | Random order | Six scores | Change vs original | Change vs random |
| --- | ---: | ---: | ---: | ---: | ---: |
| False claim approved | 26.67% | 26.02% | 25.88% | −0.79 pp | −0.14 pp |
| True claim rejected | 5.38% | 4.86% | 3.11% | −2.26 pp | −1.74 pp |

The adapted models approved 2,560 false claims in the original order and 2,484 after averaging. They rejected 516 true claims in the original order and 299 after averaging. Each denominator is 100 tables × four cue prompts × 24 adapters. The six blocks share the same tables. Treating all 9,600 decisions as independent would understate uncertainty.

For false approvals, the paired 95% table interval around −0.79 was [−4.18, +2.72] points. The separate interval across training blocks was [−1.51, −0.07]. Against a random order the intervals were [−1.37, +1.10] and [−0.77, +0.49]. For true rejections, both comparisons favored averaging in every block and both sets of intervals excluded zero. The intervals vary one source of uncertainty at a time. See the [sampling procedure](plan.md).

**The base model behaved differently.** Its false-approval rate fell from 12.25% in the original order and 17.17% under a random order to 10.50% after averaging. True rejections fell from 12.25% and 13.00% to 10.00%. Only one base model was evaluated. The adapter decision rule cannot be applied to six independent base models.

## Why the selected tables gave a different answer

| False claims | Tables | Original | Six scores | Change, points | 95% paired table interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exactly one misleading observation and two agreeing | 54 | 31.91% | 26.27% | −5.63 | [−11.23, −0.58] |
| Other patterns | 46 | 20.52% | 25.41% | +4.89 | [+1.79, +8.47] |

The original generator gives the third observation [more dispersion](../crossover/run-positions.md). Order averaging can remove both favorable and unfavorable placements. The opposing changes describe these two sets of tables. They do not isolate the effect of disagreement pattern from numerical difficulty. A policy that uses knowledge of the true winner to decide when to average would have access to the answer.

## Does the response to the training sentence survive?

We asked this secondary question during scoring, after seeing the earlier results. Consider the difference in support when the writer names the claimed method versus its alternative. How much does that difference change when the named method wins on 90% instead of 50% of the training examples? We compared this change for two evaluation sentences, one expressing a wish and one mentioning a name. Finally we compared training on wishes with training on mentions. Positive values mean that the training effect depends more on which sentence the reviewer saw in training, in the direction predicted by the [original interaction](../crossover/protocol.md).

| False claims | Original order | Six scores | Paired difference | 95% table interval for difference | 95% block interval for difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Score interaction, nats | +1.041 | +1.043 | +0.002 | [−0.082, +0.085] | [−0.047, +0.051] |
| Verdict interaction, points | +4.67 | +10.67 | +6.00 | [−2.00, +14.17] | [−2.24, +14.24] |

With averaged scores, the wish-minus-mention contrast was +0.436 nats after training with wishes and −0.607 after training with mentions. The difference was +1.043 [0.808, 1.278] across blocks. The corresponding verdict contrasts were +6.67 and −4.00 points. Their difference was +10.67 [6.59, 14.74] across blocks and [5.00, 16.83] across tables. This interaction measures changes in naming gaps. It does not imply 10.67 points more false approvals. For true claims the averaged score interaction was +0.479 nats [0.376, 0.582] across blocks and the verdict interaction was +1.50 points [−3.63, 6.63].

The [averaged interaction](results/paired/effects.csv) is positive on false claims. The [direct paired comparison](results/paired/change.csv), added after seeing the estimates, leaves any increase unresolved. Both analyses reuse the same 200 tables, 24 fits and two sentences. The apparent transfer could rely on specific words or formatting. It does not establish that the model defers to the writer's wishes.

**Numerical check.** A separate reconstruction found 41 of 9,600 averaged false-claim margins within one millionth of a nat of zero, including two exact ties. In a [post hoc sensitivity check](results/precision.csv), assigning every such decision adversarially gives a range of +7.67 to +14.50 points for the observed verdict interaction. Every block stays positive even at its lower bound. This is a deterministic range over those decisions, not a confidence interval. It does not address other numerical differences across hardware.

## Compute and verification

One L40S, 13m01s from app creation to stop. [Scoring](results/performance.csv) took 629.48 seconds at 92.46 judgments per second, with 15.36 GiB peak allocated tensor memory. All 9,700 [identity-order repeats](results/repeats.csv) matched their earlier margins and verdicts exactly. An independent implementation reconstructed the 5,000 fit-by-table error rows. A separate check matched all 2,400 original paired rows and all 2,400 [averaged rows](results/paired/tables.csv) to the saved scores. The [research log](../log.md) records the compute and archive details. The original held-out comparison is unchanged.
