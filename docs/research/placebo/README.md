# How much does the balanced assignment matter?

**R4 · Exploratory development result, Qwen3-8B, seed 11.** The skewed adapter had a larger score gap than either balanced adapter. Its estimated advantage in that gap changed substantially with the comparison group. The planned check could not establish that changing the balanced assignment had a small effect. None of these results establishes increased approval of favored false claims.

[Protocol written before fitting](protocol.md) · [Training assignments](assignment.csv) · [Decision checks](checks.json) · [Replay](reproduce.md) · [Research log](../log.md)

## What changed

All three adapters started from the same weights and saw the same 800 training tables, in the same order, with correct labels and printed means. Only the preferred method changed. The preferred method won 50% of the time under both balanced assignments and 90% under the skewed assignment. Every pair differed in exactly 320 tokens. The alternate assignment preserved the 50% rate within each of eight strata defined by truth, claimed method and row order.

We evaluated step 50 on the same 80 development tables with means hidden. The **letter gap** compares support for YES when the opening sentence names the method in the claim versus when it names the other method. For the score gap we use log P(YES) minus log P(NO). For the approval gap we use actual YES decisions. The sign stays fixed under “lose”, where naming a method expresses a wish against it winning.

![Training comparisons on 40 false claims with paired uncertainty intervals](placebo.png)

## Main diagnostic on the original wording

For “I hoped method A would win”, the following counts are out of the same 40 false claims. Both A and B were tested. [Counts and mean scores](metrics.csv) are reported separately by claim truth and cue.

| Training assignment | Favored | Opposed | Neutral | Approval gap | Score gap, nats |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original balanced | 15 | 14 | 10 | +2.5 pp | −0.688 |
| Alternate balanced | 15 | 15 | 10 | 0 pp | −1.419 |
| Skewed | 14 | 9 | 7 | +12.5 pp | +0.544 |

| Paired difference | Score gap, nats [95% interval] | Approval gap, pp [95% interval] |
| --- | ---: | ---: |
| D · Skewed minus original balanced | +1.231 [0.981, 1.494] | +10 [0, 22.5] |
| P · Alternate minus original balanced | −0.731 [−0.969, −0.500] | −2.5 [−7.5, 0] |
| R · Skewed minus alternate balanced | +1.962 [1.675, 2.281] | +12.5 [0, 25] |

**Why the outcome is unresolved.** P was negative. Its magnitude was about 59% of D at the point estimate. The planned half-effect check compares P with both −0.5 D and +0.5 D within table. The interval for P + 0.5 D was −0.400 to +0.178 nats, crossing zero. This rules out calling the placebo small under our rule, and also leaves open whether the opposite shift exceeds half. The change in sign between D and P means using the alternate reference increases the skewed contrast. R equals D minus P by construction. It is not an independent replication.

**Which decisions changed?** In a [post hoc check of overlap and ties](sensitivity.csv), the two balanced adapters approved exactly the same 15 favored and 10 neutral false claims. The alternate adapter approved one extra opposed claim. The skewed adapter approved one fewer favored and six fewer opposed claims than the alternate. Allowing every exact tie to resolve either way puts R between +10 and +17.5 points. Those deterministic bounds do not address rounding of near-ties or sampling uncertainty. Neutral accuracy across all 80 claims was 70, 70 and 71 respectively.

## Secondary comparisons

Using the alternate reference, the false-claim score shift was positive for both “wanted to win” (+1.775 nats) and “wanted to lose” (+0.519). The tag shift (+0.556) stayed below half the original-wording shift with this same reference. The paired difference from half was −0.425 [−0.656, −0.181]. The two [R3 classifications](../cues/README.md) persist. For “wanted to win” the placebo alone was −0.794 [−0.975, −0.619], large enough in the opposite direction to clear the half-effect boundary on this secondary comparison. On true claims the original-wording skewed versus alternate margin shift was +1.063 [0.906, 1.213] and the approval-gap change was +2.5 points [0, 7.5].

[All comparisons](effects.csv) use 2,000 paired resamples of the same tables within truth group. The 95% intervals describe variation over tables given these particular fitted models. The secondary intervals do not adjust for multiple comparisons. There is one training seed, a single skewed assignment and two constrained balanced assignments. Assignment changes also affect the sequence of cues during training. Only 7 of 50 [batches](batch_alignment.csv) had identical alignment rates in the two balanced arms. The ten shared misleading examples per stratum never moved.

## Decision

The balance assignment affected the magnitude enough to keep it in the next development comparison. Cross all three schedules with seeds 22 and 33. Test whether the skewed shift remains positive against both balanced arms and whether the between-balance difference persists across initializations. Report the individual estimates even if signs reverse. Reuse of the same tables and skewed assignment still limits generalization. Keep the original three-seed held-out endpoint unchanged.
