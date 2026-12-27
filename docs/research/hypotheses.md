# Hypotheses and predictions

## Additional inference and allocation

**27 December 2026 UTC.** The [preregistrations](../../studies/review_or_resample/preregistration.md) for [two distinct comparisons](../../studies/review_value/preregistration.md) and the [frozen evidence](../../studies/review_or_resample/manifests/commitment.json) govern these tests. This short index was added during acquisition, while outcomes were still closed.

| Prediction | Fixed comparison | What would challenge the interpretation |
|---|---|---|
| X1. Review yields more correct decisions than taking three additional samples. | All 20 starts, intervene on valid splits. Two writers, five published tasks, equal task and writer weights. | An unaided panel does as well, the apparent gain comes from avoiding invalid calls, or a cheaper single model dominates. Each would narrow what a positive contrast means. |
| V1. Learning signed review gain beats learning writer risk. | First three slots, OLMo on three new tasks, 10% of valid starts per task in expectation, including consensus. | A common penalty removes the difference, the router only moves capacity between split and unanimous starts, or both rules lose to stopping. |

Each endpoint counts correct answers over **all** inputs, with errors and deferrals separated in the secondary accounting. Each sign has its own two-sided paired 95% interval. A lower endpoint above zero supports a predicted sign, an upper endpoint below zero contradicts it, and other results leave direction unresolved. A claim of replication across writers requires positive lower bounds for both. The two primary comparisons do not supply two chances at one combined hypothesis. The additional [action-specificity test](../../studies/review_or_resample/publication/diagnostics.md) is exploratory.

The separate [development screen](../../studies/review_value/whitebox/assessment.md) required evidence beyond ordinary confidence **and** a matched state taken before the drafts. The latter comparison was inconclusive. Retain the descriptive finding and stop before interventions.

## Earlier hypotheses

The [original study](../reviewer/README.md#statistical-analysis) asks whether raising the preference cue’s training reliability from 50% to 90% increases the favorable minus opposing false-approval gap. The primary comparison uses printed means, author voice and step 50 across three seeds. A zero or negative estimate would challenge the predicted increase. **Held-out outcome.** The [approval-gap change](comparison/results.md) was zero at every seed. The separate positive prediction for the score gap held at every seed.

## Draft assignment and directing review

The [original prediction and adaptive addendum](../../studies/draft_eval/preregistration.md#questions-and-predictions) predate the fresh evaluation. Distribution should improve TabFact majority agreement by at least one percentage point and transfer positively to BoolQ. Conditional on the controlled response types, independent recommendation errors can help or hurt. The adaptive secondary prediction was a gain over writer majority and rate-matched random review. The noninferiority margin against full distributed review was 0.5 percentage point of correct decisions per input.

**Outcome recorded after scoring.** [The primary prediction failed](../../studies/draft_eval/assessment.md). The gain over writer majority was clear only on tables. The operational noninferiority comparison passed for both tasks, with important [coverage qualifications](../../studies/draft_eval/review.md).

## Supervision and aggregation

The [JudgeFolio protocol](judgefolio/protocol.md#predictions-exposed-to-possible-failure) sets one external screen before access to the 12 eligible test tasks. At 100 labels we predict a positive vote advantage over the history-matched single, with insufficient gain against the hindsight ceiling to pass. We expect the vote to improve from 25 to 100 labels, while the single improves faster from 0 to 100. These development-informed forecasts can fail separately. No minimum number of labels is assumed.

**Outcome after the freeze.** The [prespecified screen](judgefolio/results/screen.json) failed as forecast. The [practical advantage and paired changes](judgefolio/results/tables.md) went in the predicted directions. The vote with history did worse relative to its no-prior variant at 25 than at full pilot, contrary to the prediction. Ridge improved under both penalty schedules. [Interpretation and limits](judgefolio/assessment.md).

## Decisions with a small number of labels

- [After the direction review](judge-selection/README.md), separate improvement with audit size from the actual value of querying more judges. The [two source estimates](judge-selection/evidence.md) motivated the distinction after the fact. No prospective result or independent replication has yet established it.
- The [order pilot](order-assignment/README.md) failed the competence and concentration checks. Its prediction on a fresh assessment remains untested. Stop that branch.

- The [post-review predictions](judge-ties/plan.md) fixed the comparisons on two already observed archives. [Results](judge-ties/README.md) support lower Stanford call cost and a narrower deficit against selection. The close-team point direction held, but failed the resampling and omission tests. A larger pilot did not consistently improve the cheaper vote over selection. This does not reopen the transfer criterion.

- The [Stanford prediction](local-information/plan.md) distinguished a finite advantage over local counts from stability under resampling and a practical advantage over competing procedures. [Finite direction supported](local-information/results/finite.csv). [Stability](local-information/sensitivity/joint.csv) and [practical criteria](local-information/results/comparisons.csv) failed. The [mathematical examples](local-information/bound.md) were derived after the results.

- On [HELM](committee/plan.md) the predicted opposite movements of estimated and actual gains were observed. The model assumptions failed a feasibility check. A [later prediction](committee/audit-plan.md) that knowing mean accuracy would leave an unresolved sign failed.
- [RewardBench Safety](reward/plan.md) supported the joint prediction of improvement over random and loss against ranking. [Anthropic preferences](audit-transfer/plan.md) left the main conservative switching advantage unresolved.
- The [three-member task](dissent/plan.md) supported the predicted loss from allowing multiple exceptions after 25 labels. The [five-member task](monotone/plan.md) supported the predicted direction against unrestricted and equal-size scrambled rules. The vote failed its preselected practical test against simpler alternatives.
- [Cost](monotone/cost-plan.md), [support](monotone/support-plan.md) and [information](monotone/limits-plan.md) checks were specified on the inspected outcomes. The cheaper tie policy unexpectedly also improved agreement over the initial fit. The largest gain from the constraint arose on narrow wins. A rank-aware ceiling remains higher than observed performance. All three are exploratory.

## Calibration and verdicts

[Review checks](reviews/calibration/plan.md) were motivated by the earlier evidence. Separating calibration gaps gave the opposite sign from the simple proposed explanation, with a range across zero. Matching sample size retained a positive point estimate. [Interpretation](reviews/calibration/README.md).

The [prospective calibration plan](calibration/plan.md) predicted a larger separate-minus-shown advantage with measurement calibration than with synthetic calibration on the same new cases. The [joint interval](calibration/results/contrasts.csv) includes zero. A secondary prediction that varying majority alignment alone would reproduce the direction was unsuccessful. An [exploratory check](calibration/results.md#where-the-errors-enter) links lost accuracy to overruling a reliable name on cases where the reviewer's own accuracy was lower.

## Learning and cue placement

The [draft pilot](drafts/plan.md) predicted weaker report-free verification after predictive training. The [learning gate failed](drafts/results.md). The [placement test](placement/plan.md) predicted a larger error penalty for the 90% recipe when cue failures coincide with harder cases. The [positive estimate](placement/results.md) missed one of the two required interval criteria. The [scoring-rule comparisons](placement/decisions.md) are post hoc, including the cross-family ranking and transfer checks.

## Requested evidence held in place

The [development prediction](centered/plan.md) was that ordering an irrelevant win earlier would increase false approvals with the requested result held in the middle. Gemma alone met the [directional screen](centered/results/primary.csv). Its true approvals also increased. [Follow-up predictions](isolation/plan.md) ask whether the observed improvement requires an external numerical comparison.

[Observed](isolation/results.md) gains from removing distractors exceeded the 20-point prediction on Gemma and Qwen. Both also showed the predicted deficit for an instruction alone. Claim-based extraction fell below the predicted 80% joint success rate in both seatings. The concentration of reversed values when mention and row order conflict was post hoc.

## Specified benchmark on conflict tables

The [selection pilot](selection/plan.md) predicted measurable transfer of the name response with little relative rank loss. All three [feasibility checks](selection/results.md) passed in one matched block. The −0.39 point relative ranking change missed the three-point follow-up criterion. Layout and paired name-switch counts were exploratory.

The subsequent [layout plan](layout/plan.md) predicted a positive first-row left advantage and a smaller left advantage in the second row. Both planned rank contrasts passed on all three unadapted checkpoints. The [verdict-change prediction](layout/results.md) held on Qwen and Gemma and reversed on Llama. Llama failed the agreement control.

## Separate prospective follow-up

[Evidence visibility](evidence-visibility/protocol.md) uses 400 fresh tables and the six final adapters. Predict that hiding the means increases the training effect on the false-approval gap and moves more neutral false claims near the decision threshold. Check whether the paired change in the continuous effect is small on the prespecified scale. Preserve an inconclusive result if precision is insufficient. [Inputs and analysis](evidence-visibility/README.md) were frozen before scoring.

**Observed after verification.** Both [directional predictions](evidence-visibility/results.md) were supported. The score interaction interval crossed the +0.5 nat boundary, leaving the prespecified magnitude question unresolved.

## Historical assignments on fresh tables

[Assignment protocol](assignment/protocol.md) predicted a larger training increase in hidden favored false approvals for the alternate assignments averaged together than for the original pair, with a separate criterion for opposite directions. [The difference met its criterion](assignment/results.md). The favored reversal did not.

## Wishes versus mentions on the assignment panel

The [local plan](mention/protocol.md) predicted a larger change in the hidden false score gap under wishes than simple mentions. The [paired interval](mention/results.md) was positive. These are new mention outcomes on reused tables. The design follows knowledge of earlier wish results.

## Training and evaluation sentences crossed

The [development protocol](crossover/protocol.md) predicted that raising naming reliability would change the score gap more for the trained sentence. It required a positive interaction plus opposite signs with both component intervals excluding zero to claim a reversal. [The score contrast met the criterion](crossover/results.md). The corresponding difference in false approvals lacks precision. Neither result establishes whether the model transfers across new paraphrases.

## Changing the desired winner

The [development comparison](wording/plan.md) tested whether the change in the naming gap stayed positive or switched sign under lose across two wordings. [Neither pattern passed](wording/results.md). The new lose interval included zero across blocks. Direct comprehension failed on one shared item, precluding a semantic interpretation under the working rule.

## Changing only run order

The [paired reorder](order/plan.md) predicted more false approvals when the misleading run was last than when it was in one of the first two positions. [Both intervals exceeded the practical reference](order/results.md) for adapters. The base contrast had the opposite sign. A check excluding position two weakened the evidence for a last-versus-first difference across tables.

## Averaging across orders

The [full-panel working plan](ensemble/plan.md) predicted less benefit than on the 54 selected false tables. The change fell from −5.63 to −0.79 points. [None of six blocks](ensemble/results/decision.csv) met the practical rule. A secondary prediction made while scoring was that the training-sentence interaction would survive, with opposite component signs. The [averaged scores](ensemble/results/paired/effects.csv) showed that pattern. Its change from the original interaction remains unresolved.

## Unseen first sentences

[Transfer study](transfer/plan.md). Expect a positive original score interaction and a smaller positive interaction pooled across three unfamiliar sentence pairs. Compare to half of the new original-order estimate using the same tables and training blocks. The log records the tests that would weaken this reading.

**Observed.** The [fresh-table estimate](transfer/results.md) was positive, smaller than the original and positive on each pair. Both intervals around the paired half-size comparison crossed zero. Two of four mention sentences failed the direct checks. Retain the numerical result with that qualification.

## Rank reversal

The [working plan](reversal/plan.md) predicted a larger increase in support for the higher-ranked method after training with wishes than after training with mentions, relative to a layout control. The main [score contrast](reversal/results.md) and direct wish-frame comparison failed the rule. The opposite-signed verdict interaction motivated the subsequent [decomposition](reversal/results/scale.csv).

## Development predictions recorded before each comparison

Each follow-up used earlier observations and the same development tables. These checks are exploratory. For the reversal and transfer checks, keep the literal letter comparison fixed even under “lose”. Compare the YES versus NO log margin when the cue names the method in the claim with the margin when it names the other method. Take the skewed gap minus the original balanced gap.

| Record | Prediction and discriminating outcome | Assessment |
| --- | --- | --- |
| [R1 difficulty](../reviewer/difficulty.md#decisions) | Expect a positive false-approval gap change with printed means, potentially larger without them. A nonpositive interaction would challenge the latter prediction. | [Printed change zero, interaction positive with an interval reaching zero](pilot/effects.csv). |
| [R2 verb swap](pilot/reversal_plan.json) | Tracking only the desired winner predicts that changing win to lose reverses the sign of the score shift. | [The sign persisted](pilot/reversal.csv). |
| [R3 wording](cues/protocol.md) | Both paraphrased verbs should give positive shifts, larger for win. A negative lose shift following a positive win shift would challenge persistence. | [Both positive, larger for win](cues/effects.csv). |
| [R3 color tag](cues/protocol.md) | A method marked in blue should retain at least half the original win shift. An interval wholly below that boundary challenges substantial transfer. | [Below half](cues/checks.json). |
| [R4 assignment](placebo/protocol.md) | Switching balanced assignments should shift the gap by less than half the original effect in either direction. Skewed minus alternate should remain positive. | [Magnitude unresolved, skewed contrast positive](placebo/checks.json). |
| [R5 crossed replication](replication/protocol.md) | All four false-claim win score shifts are positive. The mean lose score shift stays positive but weaker. | [All four win score shifts were positive. The mean lose score shift was positive and smaller, with one reversed ordering.](replication/effects.csv) |
| [R6 two-name reversal](roles/protocol.md) | Predict a positive desired-winner margin shift on false claims. Consistent opposite wording signs require all four paired cells. | [Positive in all four. Opposite wording signs in three.](roles/effects.csv) Direct comprehension fell short. |
| R6 exploratory letter comparison after direct questions | False-claim shift smaller when the claim names A. | [Smaller by 0.416 nats](roles/exploratory_letters.csv). Table composition remains confounded. |
| [R6 scale diagnostic](scale/protocol.md) | The desired-winner gap relative to neutral true–false separation increases in all four comparisons. | [All four increased](scale/estimates.csv). Both numerator growth and denominator compression contributed. |
| [R7 method exchange](relabel/protocol.md) | A minus B is negative on the same false tables in all four comparisons, with the pooled interval below zero. | [All four negative, mean −0.520 nats, interval −0.669 to −0.370](relabel/effects.csv). |
| [R8 printed means](printed/protocol.md) | Zero cued false approvals, positive printed score shift, larger hidden shift in both assignments and a pooled interaction interval above zero. | [Floor and printed shift reproduced.](printed/README.md) Both interaction estimates were positive but the pooled interval included zero. |
| [R9 printed wish reversal](polarity/protocol.md) | Positive “lose” score effect in both assignments with a pooled interval above zero, and no cued false approvals. | [Both predictions failed.](polarity/README.md) Assignment means were −0.150 and +0.491 nats. One false approval occurred. |
| [Matched tag pilot](tag-transfer/protocol.md) | Predict a positive familiar wish minus familiar tag effect on hidden false scores and a positive training cue × evaluation cue interaction. | [First prediction contradicted, second supported in this pilot.](tag-transfer/README.md) A difference in verdict effects remains unresolved. |

The half-effect boundaries were local diagnostic choices. See [negative results](negative-results.md) and [pending decisions](decisions.md) before adding a hypothesis. Preserve old predictions when recording later revisions.
