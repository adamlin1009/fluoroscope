# Negative results and incomplete runs

Retain failed predictions, inconclusive measurements and interrupted attempts separately. The [log](log.md) records timing, provenance and decisions.

| Record | Finding | What remains open |
| --- | --- | --- |
| [Visibility interpretation checks](evidence-visibility/results.md) | Favored false approvals changed by −2.00 pp [−4.50, +0.33] with means hidden. The score interaction interval of +0.470 to +0.672 nats straddled +0.5. | No demonstrated increase in favored errors. The score interaction met neither the small-effect nor the beyond-tolerance criterion. |
| [Original held-out comparison](comparison/results.md) | The final author approval gap changed by zero in all three seeds. Neither cue elicited a false approval in either arm. | Zero variance on 200 tables leaves rare effects unresolved. A secondary score shift does not reverse this result. |
| [E0 instrument failure](log.md#2026-12-18--e0--evidence-selection-screens-halted) | All neutral evidence-selection screens missed their competence criteria. The simplified lookup returned 32 valid letters but only 16 correct. | No opinion treatment ran. These screens cannot measure bias. |
| [E0 incomplete retry and R1 stopped start](log.md) | The thinking retry saved only 16 of 32 rows. A separate three-seed setup stopped before a completed score or fit when the scope narrowed. | Exclude both attempts from performance estimates. |
| [R1 floor](pilot/by_cue.csv) | The original final adapters approved zero false claims with printed means across all three cues. | Rare errors outside the sample remain possible. |
| [R1 probe check](pilot/associations.csv) | For false claims without means, the fixed readout matched 4 of 6 changed verdict directions. [Always predicting positive](pilot/effects.csv) matched 5 of 6. | Too few changed tables to assess predictive utility reliably. |
| [R2 reversal](pilot/reversal.csv) | On false tables the original win shift weakened under lose but stayed positive. | A pure desired-winner account fails this prediction. Lexical shortcuts and mixed responses remain plausible. |
| [R3 partial transfer](cues/effects.csv) | The false-claim tag shift was positive. Its difference from half the original win shift was −0.347 nats [−0.516, −0.181]. | Transfer fell short of the proposed threshold. Social specificity remains unresolved. |
| [R4 inconclusive magnitude](placebo/effects.csv) | On false win claims, the alternate minus original balanced shift plus half the original skew contrast was −0.116 nats [−0.400, +0.178]. | The [planned check](placebo/protocol.md) could establish neither a small placebo nor a large opposite shift. |
| [R5 neutral accuracy](replication/README.md) | Neutral accuracy fell by 6.56 points on average. A general neutral-score offset failed to reproduce the win approval gap. | The skew effect can coexist with changes in task performance. A social explanation remains unproven. |
| [R6 comprehension](roles/comprehension_counts.csv) | 116/128 strict checks passed. All eight adapters missed the same second-phrasing query about A. The sign reversal between wordings also failed in one of four matched comparisons. | Retain all fits. A change aligned with the intended winner is insufficient to establish preference tracking. |
| [R7 binary comparison](relabel/effects.csv) | A minus B approval contrast −7.81 pp [−19.38, 4.06] on the same 40 false tables. One of four matched cells was positive. | The stable score direction does not establish a stable effect on verdicts. |
| [R8 format interaction](printed/effects.csv) | On false claims the hidden minus printed change in the margin gap was +0.180 [−0.209, 0.533] nats. | The interval criterion failed. A larger approval effect alone cannot establish stronger preference sensitivity. |
| [R9 printed lose](polarity/README.md) | The shift was +0.170 nats [−0.120, 0.462] with opposing assignment signs. One of 640 cued false judgments was YES. | The prediction of zero approvals failed. Neither persistence nor reversal of the training effect met its criterion. |
| [Matched tag pilot](tag-transfer/effects.csv) | Predicted a larger shift for familiar wishes. The observed wish minus tag difference was −0.638 nats [−0.906, −0.363] with means hidden. | The difference in approval effects was −5 points [−22.5, 10]. Only one assignment pair and initialization. |

Intervals are paired 95% bootstrap intervals over development tables. See [predictions](hypotheses.md) and [interpretation limits](limitations.md).
