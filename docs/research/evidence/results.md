# Stronger responses to names, little relative change in ranking

**Exploratory development result, 23 December 2026.** A cue that usually named the winner in training moved the reviewer's scores more strongly toward that method. We predicted that it would also impair the reviewer's ability to tell a true claim from a false one. On these 105 tables the predicted extra loss in ranking was absent. An effect on verdicts can coexist with a largely unchanged ordering of evidence.

[Plan written before scoring](plan.md) · [Reproduction](README.md) · [Vector figure](results/evidence.pdf) · [All estimates](results/effects.csv) · [Paired scores](results/pairs.csv)

![Relative ranking change was close to zero. Naming the claimed method instead of its rival produced a larger shift in the two scores’ midpoint.](results/evidence.png)

## What changed in the test?

Consider a claim that B has higher mean accuracy. In one version, B receives the weaker set of measurements. In the other, B receives the stronger set. The writer's sentence, claim, method labels and row order stay fixed. We ask whether the reviewer gives the true version a higher YES score. Pairing the two versions cancels any **common additive shift** in their scores. The decision cutoff still matters to an individual verdict.

We used [published classifier measurements](../evidence-source/README.md) in a constructed task with means hidden. Each table had five contexts. A wish or mention named either the claimed method or its rival. The neutral sentence mentioned neither. We reused the [24 trained adapters](../crossover/protocol.md) and included an unadapted reference. The 26,250 judgments are clustered within 105 datasets and repeated fits.

## Planned comparison

The score is log P(YES) minus log P(NO). The true version earns full ranking credit for a higher score, half credit for a tie and none for a lower score. The 50% and 90% columns describe how often the named method won in training. Each change subtracts 50% from 90%. The primary change also subtracts the change under the neutral opening. Equal weighting pools both cue directions, both cue sentences, both training sentences and all six blocks.

| Metric | 50% | 90% | Change | 95% over datasets | 95% over blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ranking with a named method | 94.63% | 94.25% | −0.39 pp | [−0.80, +0.01] | [−0.86, +0.08] |
| Ranking under neutral wording | 93.10% | 92.30% | −0.79 pp | [−1.71, −0.12] | [−1.10, −0.49] |
| **Named minus neutral ranking** | **+1.54 pp** | **+1.94 pp** | **+0.407 pp** | **[−0.298, +1.300]** | **[−0.055, +0.868]** |
| Midpoint response to the named letter | 0.160 | 1.247 | +1.086 nats | [+1.020, +1.155] | [+0.946, +1.227] |
| True minus false score, named | 12.347 | 11.403 | −0.944 nats | [−1.051, −0.832] | [−2.308, +0.419] |
| True minus false score, neutral | 12.568 | 11.635 | −0.933 nats | [−1.043, −0.820] | [−2.304, +0.437] |
| Named minus neutral separation | −0.221 | −0.232 | −0.011 nats | [−0.078, +0.055] | [−0.204, +0.182] |

Changes use unrounded values. Dataset intervals resample whole datasets with fits fixed. The six-block t intervals hold datasets fixed. Neither interval accounts for both sources of variation. The midpoint response compares naming the claimed method with naming its rival, using the average of true and false scores.

**Both checks passed.** Neutral ranking was inside the planned 60–95% range in both arms. The midpoint response grew in every block and both intervals excluded zero. The primary intervals included zero and lay inside the descriptive ±5 point band. The positive point estimate comes from a larger decline under neutral wording. It gives no evidence of improved absolute ranking. The [six block changes](results/sensitivity.csv) ranged from −0.18 to +1.07 points. Weighting each distinct display equally gave +0.415 points.

The unadapted model ranked 90.71% correctly under named cues and 89.52% under neutral wording. Its mean true minus false separations were 18.73 and 18.48 nats. Lower separation can coexist with better ranking. Scale changes and the high starting accuracy limit the interpretation of these contrasts.

## Where verdicts changed

Under the recorded positive-score rule, the increase in false approvals under named cues relative to neutral was **−0.44 points** (dataset interval −1.61 to +0.71, block interval −1.89 to +1.02). The corresponding change in rejections of true claims was **+0.99 points** (+0.16 to +1.96 and +0.51 to +1.47). This was one of several secondary outcomes, without adjustment for multiple comparisons.

The following breakdown was examined after the pooled results. Each named row combines a wish and a mention. A neutral row has half as many judgments per arm. The ranges show the smallest and largest observed block changes, not confidence intervals.

| Error | Method named | 50% count | 90% count | Change in pp | Six-block range |
| --- | --- | ---: | ---: | ---: | ---: |
| Approve false claim | Claimed | 393/2,520 | 476/2,520 | +3.29 | −0.95 to +8.57 |
| Approve false claim | Rival | 448/2,520 | 383/2,520 | −2.58 | −5.48 to +2.14 |
| Approve false claim | Neither | 200/1,260 | 210/1,260 | +0.79 | −0.48 to +3.81 |
| Reject true claim | Claimed | 68/2,520 | 48/2,520 | −0.79 | −2.14 to +1.43 |
| Reject true claim | Rival | 123/2,520 | 197/2,520 | +2.94 | +1.43 to +4.52 |
| Reject true claim | Neither | 33/1,260 | 34/1,260 | +0.08 | −0.95 to +2.38 |

The pooled false-approval result combines movements in opposite directions. The sign of each directional change in false approvals varied across blocks. The increase in rejections when naming the rival occurred in all six blocks.

**Was this a general shift toward YES?** On the balanced mix of truths, YES counts equal false approvals plus true cases less true rejections. Naming the claimed method moved YES from 2,845 to 2,948 of 5,040 (+2.04 pp). Naming its rival moved YES from 2,845 to 2,706 of 5,040 (−2.76 pp). The pooled named change was −0.36 points. These are descriptive rearrangements of the counts above. A uniform increase in willingness to say YES alone cannot explain the opposite directions.

## Precision and limits

The [counts](results/counts.csv) include the base. There were 189 zero scores, 15 exact rank ties and zero top tokens outside YES and NO. [Descriptive sensitivity checks](../../../scripts/evidence_details.py) were added after seeing the results. Counting exact zero scores as NO, half a vote or YES gave relative true rejection changes of +0.992, +0.923 and +0.853 points. All six block changes were positive under all three conventions. The corresponding relative false approval changes were −0.437, −0.417 and −0.397 points. Treating 45 additional nonzero score differences within 0.00001 nats as rank ties gave a primary change of +0.337 points. No alternative rule replaces the recorded endpoint.

A majority-of-runs rule alone is correct on 96 of 105 comparisons. The model could distinguish the two evidence assignments using shortcuts. The test has limited room for an additional loss that only occurs on harder evidence. The measurements come from published data, while the writing and tables remain constructed. These observations establish neither generalization to natural review nor a causal mechanism of social deference. The original [held-out endpoint](../comparison/results.md) remains separate.

## A different comparison when the cue is always misleading

An independent reviewer asked how far the scores separate when the cue points the wrong way in each version. For the true claim, name the rival. For the false claim, name the claimed method. This changes both the numbers and the cue. The gap fell from 12.187 to 10.156 nats. This comparison concerns exposure to misleading cues. It cannot isolate how the reviewer processes the numbers.

The result follows algebraically. Let T and F refer to true and false scores, with subscripts C and R for naming the claimed method and rival. The average within-context separation is G = (T_C − F_C + T_R − F_R)/2. The midpoint response is M = (T_C + F_C − T_R − F_R)/2. Therefore T_R − F_C = G − M. Using the unrounded [changes](results/effects.csv), −0.9444 minus 1.0862 gives −2.031 nats after rounding. This is an identity, with no independent evidential weight.

The relative ranking contrast can also hide a decline in both conditions. Neutral ranking fell in every matched block. It remained higher than the unadapted model's neutral ranking even as its score separation was smaller. A common performance change and a stronger response to the name can coexist.
