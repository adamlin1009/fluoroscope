# Who actually decided the vote?

**Exploratory explanation of the [development result](README.md).** If an evaluator independently flips a coin for each judge, an order-sensitive panel can look much weaker than a panel given one shared coin. We saw a large example in **one** trio. The open-weight panel gained 4.95 percentage points from shared presentation. The other trio changed by −0.39 points. A blanket preference for either method would require evidence beyond these fixed comparisons.

## Three different ways to randomize order

- **Independent.** Randomize separately for each judge.
- **Shared.** Draw once for the comparison. Give all three judges the same presentation.
- **Cancellation.** Use both orders in the *pilot* to find cases where one judge keeps the same answer and two change. Choose the global schedule that most often makes the latter two oppose each other, with equal weights for ties. Apply that one distribution to new cases with a fresh fair joint flip. The rule uses no human preferences, but observing both orders in the pilot costs six requests per comparison.

Every judge sees each order with probability one half in all three methods. None uses the answers to choose the order for a new case. The two policies fitted to human references in the [primary comparison](README.md#results-on-different-questions) are separate.

## Review load

These changes use **all complete development assessment cases** in each panel. A review means the judges were not unanimous. Mistakes avoided are the drop in *wrong unanimous* decisions per 1,000 inputs, before human review. Brackets are the middle 95% of 2,000 paired question resamples with refitting. Comparisons and orientations within one question stay together.

| Change of rule | Majority agreement, points | Extra reviews per 1,000 | Mistakes avoided per 1,000 |
| --- | ---: | ---: | ---: |
| API · independent → shared | −0.39 [−1.64, +0.82] | +3 [−17, +23] | +3.6 [−6.6, +13.9] |
| API · independent → cancellation | +1.04 [−1.19, +2.27] | +15 [−17, +34] | +2.3 [−9.4, +12.3] |
| API · shared → cancellation | +1.43 [−1.03, +3.72] | +12 [−29, +45] | −1.3 [−20.3, +15.1] |
| Open · independent → shared | +4.95 [+3.15, +6.76] | +85 [+66, +105] | +17.9 [+8.9, +27.3] |
| Open · independent → cancellation | +4.49 [+2.69, +6.21] | +92 [+74, +111] | +23.6 [+16.0, +32.6] |
| Open · shared → cancellation | −0.46 [−1.47, +0.37] | +7 [−3, +17] | +5.8 [+1.1, +12.3] |

An accounting check follows from the three-vote identity. In the table's units, **extra reviews = 10 × majority gain in points + 2 × mistakes avoided**, before rounding. Both majority agreement and automatic reliability can improve if humans review more. The archive cannot tell us what the human reviewer would decide.

The extra reviews alone do not explain all the difference. Suppose the rule with greater coverage randomly sends just enough of its unanimous cases to review to match the other's acceptance rate. Compared with independent orders, shared presentation still avoided an estimated 10.6 [3.1, 17.8] mistaken acceptances per 1,000 open-panel inputs. This comparison adds random deferral after voting. It addresses a fixed review budget, a different question from requiring the voting rules themselves to be equally unanimous.

**Operational check.** On all 497 comparisons with decisive human preferences, defer if any requested judge ties or is missing. Cancellation versus independent gained 4.53 points [2.72, 6.28] among answered comparisons, with 89 [71, 107] extra reviews and 22.4 [15.0, 30.7] fewer mistaken acceptances per 1,000 open-panel inputs. The two policies answered 91.85% and 91.80% of comparisons respectively. The complete-case identity no longer applies.

[All contrasts and intervals](review_cost.csv) · [Original policy means](policies.csv) · [Calculation](../../../scripts/consensus_review_cost.py)

## Where the change comes from

In the open-weight panel, Llama, Mistral and Qwen were ordered in that sequence. Only **152 of 434** comparisons could change *expected* majority agreement under these four schedules. Those are exactly the ones with a single judge that kept the same candidate across the two presentations.

Llama was that judge on **142 of 152**, covering 59 question texts. On 136 of those 142, Mistral picked slot B both times and Qwen picked slot A both times. Under shared presentation their votes cancel. The majority follows Llama. With independent presentation, half the time the two changing judges agree on a candidate chosen uniformly at random.

| Cases with only Llama stable | Llama agrees with human | Llama disagrees | Change in expected agreements, shared minus independent |
| --- | ---: | ---: | ---: |
| Other judges choose opposite slots | 111 | 25 | $(111-25)/4=+21.5$ |
| Other judges both choose B | 5 | 1 | $(1-5)/4=-1.0$ |

The factor of four comes from a one-half chance of overriding the stable judge and a one-half chance that the random override changes the verdict. Together those rows explain **20.5 of 21.5** additional expected correct majorities in the open panel. The learned cancellation schedule `011` reverses Mistral and Qwen together. It preserves their relationship on all 142 comparisons, so it cannot improve on the shared order there.

Cancellation versus shared moved expected majority agreement on just **seven distinct questions** in this trio. Only **four questions** contributed changes in mistaken unanimity. Even the positive resampling range for that last contrast rests on thin support. The open panel also included 26 cases where all three judges changed candidates. There expected majority agreement is always one half. Unanimity can still change.

[Raw generated-choice patterns](slots.csv) · [Counts and affected questions](contributions.csv) · [Per-judge response completeness](checks.csv)

## Does the panel beat the judge it follows?

On the 434 complete open-panel comparisons, the single judge selected using 25 audited comparisons averaged **86.95%**. Cancellation averaged **85.60%**, a difference of −1.36 points [−3.16, +0.65]. The API difference was +1.39 [−1.36, +4.20]. One selected judge takes one call and a majority takes three after calibration.

There is also a fit-free check. The best achievable agreement of any global mixture cannot exceed the best of its four component schedules. Compare that row to the best individual *chosen in hindsight* using the same cases and orientation averages.

| Trio | Best global schedule | Best individual | Maximum possible excess |
| --- | ---: | ---: | ---: |
| API | 662/770 | Gemini, 655/770 | +0.909 points |
| Open | 747/868 | Llama, 757/868 | −1.152 points |

These fractions come directly from [eight schedule counts](schedules.csv) and [the single-judge recount](certificate.csv). Hindsight is generous to both sides. This establishes a constraint on the value of ordering on these tables. It does not establish that an auditor with 25 labels could always identify the best fixed member.

**Design implication.** Compare coordinated ordering with a single common coin as well as independent coins. Check whether an apparent ensemble gain amounts to following a strong member. Show the number of human reviews and the number of questions that can actually change the result. The two panels here were prespecified, but the attention to this contrast and decomposition followed observation of the data. The pilot, development cases and models are reused. There is no independent replication.
