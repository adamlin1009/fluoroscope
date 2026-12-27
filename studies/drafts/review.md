# Draft assignment pilot · review brief

[Pilot report](results/v2/PILOT.md) · [Four-page summary](results/v2/pilot.pdf) · [Proposed evaluation manifest](results/v2/manifest.json) · [Run the public checks](README.md#verify-the-public-checkpoint)

**The question** is whether changing who receives the same draft can change majority agreement while the expected accuracy of every individual stays fixed. On each item, the three readers evaluate every draft. Compare the three shared-column panels with all six permutations of the same nine votes. Each reader sees each draft exactly one third of the time under either policy. The counterfactual unit is the original source group.

**Scope.** This is a feasibility check using 192 TabFact and 192 BoolQ training groups. The pre-inference [local seal](frozen/v2.json) and [protocol](protocol.md) precede this public checkpoint. Neither main roster has been run. No natural-draft votes have been scored against the pilot labels. Both [sample sizes](results/v2/sizes.json) and the two proposed rosters were saved before the unaided-only selection of [Gemma](results/v2/choice.json) for the pooled control.

## What the blind data say

| Quantity | TabFact | BoolQ |
|---|---:|---:|
| Complete grids | 188 / 192 | 183 / 192 |
| At least two readers changed across drafts, complete grids | 20 / 188 | 0 / 183 |
| Assignments can change majority probability, complete grids | 18 / 188 | 0 / 183 |
| Among complete grids with conflicting writer verdicts | 14 / 19 | 0 / 5 |
| Among complete grids with unanimous writer verdicts | 4 / 169 | 0 / 178 |
| At least two readers switched between bare NO and YES advice | 58 / 183 | 11 / 174 |
| Maximum absolute gain on these grids, including worst fills | 3.385 pp | 0.174 pp |
| Proposed fresh groups | 1,700 | 1,200 |

[Anonymous grid counts](results/v2/anonymous_counts.json) · [Breakdown by draft type](results/v2/opportunity.json) · [Table roster](results/v2/tabfact.proposed.jsonl) · [Passage roster](results/v2/boolq.proposed.jsonl) · [Implementation](opportunity.py)

**How to check the ceiling.** Among the complete TabFact grids, 15 permit a change in majority probability of a third and three permit a change of a sixth. That totals 5.5 expected decisions in magnitude, before possible cancellation. The four incomplete grids can add at most one expected decision. Even giving every change a favorable sign yields at most 6.5 / 192, or 3.385 percentage points. On BoolQ the total is at most a third of one decision across 192 cases. These are limits for these particular pilot cases. The [direct recount](results/v2/independent.json) and [public checker](public_review.py) recover them by enumerating the assignments and binary fills.

The full-data hypothesis is at least one point on TabFact and the same **direction** on BoolQ. The pilot cannot identify a winner. Only one of the nine incomplete BoolQ grids can move under **any** completion. Passage replication may be limited by the near absence of cases on which assignment matters. The association with writer disagreement was examined after seeing the unsigned counts. It may reflect common task difficulty. It does not justify selectively evaluating disagreements.

## Where scrutiny would help

1. **Rare changes.** A one-point target can be in range on the tables while the passage effect remains difficult to resolve. Are the [nominal sizing calculation](design.py) and [exploratory rare-event bounds](opportunity.py) interpreted appropriately? The latter require independent draws and an unchanged distribution.
2. **Missingness.** V1 failed and was [quarantined](results/v1/quarantine.json). V2 also crossed the 1% diagnostic threshold. The [48-case](results/v2/tiny.diagnosis.json) and [384-case](results/v2/rest.diagnosis.json) reviews found responses outside the frozen format after the allowed retry. All failures remain deferrals. Mistral accounted for all 26 invalid natural reviews. Which interpretations survive nonrandom missingness?
3. **Practical comparison.** Distribution takes six nominal calls. Sharing and pooling each take four. Does the design distinguish a change in dependence from an operational advantage, given unequal token counts and shared batching?
4. **External validity.** All reviewers see the same original source. The intervention concerns the reuse of advice. Independently gathering evidence would be a different intervention. Neither this pilot nor the [earlier JudgeFolio comparison](../../docs/research/judgefolio/assessment.md) identifies the cause of the other study’s results.

**Compute at the pilot checkpoint.** On one M3 Pro the retained pilot took 2.60 model-loop hours including repeats and loading. Peak Metal allocation reached 18.18 GiB. The 2,900-case design entails 63,800 nominal calls. At the local pilot rates, the [projection](results/v2/technical.json) is 19.90 active device-hours, or 20.15 hours with proportional overhead. These estimates do not transfer directly to a new backend.

The [research log](log.md) records changes and negative results. Both evaluation rosters remained sealed when this pilot closed. The investigator authorized a separate BF16 evaluation with the same rosters and a secondary review policy triggered by disagreement. Changes in how often an assignment matters do not show that asking reviewers improves on a vote among the writers.
