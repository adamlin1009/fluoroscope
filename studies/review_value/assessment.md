# Can we learn which decisions review will improve?

**27 December 2026 UTC · The registered transfer comparison is inconclusive.** There is evidence that these reviewers help on selected cases. We have no clear evidence that the extra historical supervision needed for the net-value rule pays for itself.

[Manuscript and appendix](../review_or_resample/report/paper.pdf) · [Registered plan](preregistration.md) · [Frozen predictors](predictor) · [Full rate curves](../review_or_resample/report/value_or_risk.csv) · [Reproduction](../review_or_resample/publication/README.md)

## Different labels for the same features

A writer can be wrong on a question that is also difficult for the panel. To decide whether to pay for review, subtract the panel's chance of failing to return a correct answer from the writer's error risk. This is the conditional gain. With equal costs and a fixed volume, sort by this gain. With only an upper limit, leave negative-gain cases alone. Risk alone suffices if the conditional rate of repair and the conditional loss of correct verdicts are constant across inputs. [Theory](theory.md) gives the proof, reversals and conditions for unequal costs. These are consequences of existing triage theory. The [prior-art review](literature.md) and [comparison matrix](../review_or_resample/publication/precedents.md) document earlier learned gain and risk comparisons.

We trained on 2,897 eligible Qwen triples from 2,900 previously scored cases. Only 200 were splits. One learner predicted writer error and the other predicted the expected change from distributed review over the six possible assignments. The [development analysis](development.md) used nested folds grouped by linked sources. We froze the two fitted functions, then [committed their predictions](../review_or_resample/predictions/forecasts.json) before acquiring any new reader answers. Neither forecast can see additional writer responses, future costs, reader output or a reference at deployment.

## Joint model and task transfer

Each policy could review exactly 10% of valid initial OLMo triples in expectation, within each of SEM-TAB-FACTS, SciTail and RuleTaker. There were 3,647 inputs, 3,314 eligible starts and 331.4 expected reviews. The following rates weight tasks equally. Hence 333 invalid starts in the pooled counts translate to 72.66 immediate deferrals per 1,000 on the registered scale. Additional reader failures account for the rest.

| Per 1,000 original inputs | Value | Risk |
|---|---:|---:|
| Correct | 651.50 | 649.71 |
| Wrong | 274.50 | 276.23 |
| Deferred | 74.00 | 74.07 |
| Writer mistakes sent to review | 42.48 | 42.74 |
| Corrected | 19.46 | 18.35 |
| Newly wrong | 9.20 | 9.93 |
| Correct answers lost to deferral | 0.79 | 0.74 |

Rounded separately. Source [operating measures](../review_or_resample/report/tables.zip), `operating_10.csv`, task `new`, writer `olmo`. Each gain equals corrections minus newly wrong decisions minus losses to deferral. It also equals selected writer errors minus all wrong and deferred reviewer decisions.

**V1.** Value minus risk gave **+0.179 percentage points** [−0.256, +0.557] per original input. This leaves both a loss and a useful gain possible. Each rule improved on stopping, by +0.948 [0.347, 1.440] and +0.769 [0.196, 1.281] respectively. The [independent recount](results/audit_routing.json) and [effect reconstruction](../review_or_resample/results/primary_totals.json) agree. The 10,000 paired source draws kept writers, assignments and variants together and refilled the quota in each draw. Their uncertainty conditions on this bank and fitted rules.

| Review capacity | Value over stopping | Risk over stopping | Paired difference, 95% interval |
|---|---:|---:|---:|
| 1% | +0.035 | −0.044 | +0.079 [−0.106, 0.276] |
| 5% | +0.247 | +0.231 | +0.015 [−0.418, 0.278] |
| **10%** | **+0.948** | **+0.769** | **+0.179 [−0.256, 0.557]** |
| 20% | +1.248 | +1.075 | +0.173 [−0.297, 0.626] |
| 50% | +1.795 | +1.764 | +0.032 [−0.267, 0.315] |
| 100% | +2.169 | +2.169 | 0 by identical allocation |

All changes are percentage points. The other capacities are secondary. A nondeployable oracle using the realized gain would improve by 6.04 points at 10%. Its selection requires future reader performance and labels. The gap is an upper bound on what better rankings could gain on these recorded cases. It supplies no evidence that the required distinctions are predictable.

## Why the main test has limited resolution

- **Few changed decisions.** The maximum expected overlap was 206.2 reviews, the sum of the smaller inclusion probability on each input. The two assignments of probability differed on 254 inputs. Only 136 had nonzero contributions, 67 favoring value and 69 favoring risk. Magnitudes and task weights matter. Only 13 were on SEM-TAB-FACTS, with one third of the primary weight. [Pooled counts](../review_or_resample/results/denominators.json) and [cutoff diagnostics](../review_or_resample/report/paper.pdf) describe the observed support. It varies across resamples.
- **Both rules acted on splits.** Of the 1,178 valid majority mistakes, 671 were unanimous. The error rate on unanimous cases was 671 of 2,207. Neither ranking reviewed any at the principal rate. That fraction describes where mistakes occur. The value of correcting them depends on reviewer performance.
- **Different evidence requirements.** Both targets receive the same predecision features and learner opportunities. Value supervision needs historical panel outcomes on top of references. Both mean forecasts underestimated the observed outcome on the new tasks, with biases of −12.45 points for risk and −3.55 for gain. A common offset need not hurt ranking. A controlled comparison using the same penalty and no clipping yielded +0.25 [−0.20, +0.59] points. The full value score versus votes-only risk gave −0.04 [−0.46, +0.23]. The comparison between boosted fits was also unresolved. [Tables and ablations](../review_or_resample/report/tables.zip).
- **Limited evidence of specificity.** Qwen on the new tasks gave +0.03 [−0.33, +0.27] points. On OLMo and the original benchmarks the result was −0.64 [−1.11, −0.22]. The [exploratory allocation interactions](../review_or_resample/results/diagnostics.json) show no clear advantage unique to review over continuing to sample or consulting the panel without drafts. Choosing two references adversarially can bring the primary estimate to or below zero with the allocations fixed. That bound does not estimate actual reference error.

## What would challenge the negative reading?

A separate 10% quota **inside unanimous cases** gave value routing −0.08 [−0.44, +0.31] points over accepting their answers. The paired contrast with risk was −0.06 [−0.36, +0.24]. SciTail and RuleTaker point in different directions. More data or a more reliable reviewer could matter. No subgroup replaces the original test.

In the [perturbation control](perturbations.md) with OLMo on the three transfer tasks, a changed instruction order exposed unanimous cases with much higher risk (+22.68 [11.91, 33.41] points for dissent versus agreement). The difference in gain from review remained uncertain (+2.62 [−0.98, 6.35]). Charging for the additional probe changed the practical comparison with a split-first policy to −0.48 [−0.77, −0.19] points at equal modeled spend.

In the [separate white-box study](whitebox/assessment.md), adding a pre-verdict state to text and confidence improved prediction of unanimous errors on the development holdout. We could not distinguish this from an equally sized prompt-state readout. The predeclared screen stopped the intervention. Error detectability alone cannot demonstrate that a different model can repair the error.

## Deployment decision

In the transfer comparison the value rule averaged 3.278 nominal requests and 3.367 attempts per input, including retries. It used about 1,266 prompt tokens and 73 output tokens, 2.30 seconds of modeled latency and USD 0.0366 per 1,000 inputs at recorded batch utilization. Feature extraction and scoring took about 0.33 ms per input on the measured CPU path. At matched modeled dollars value minus risk was +0.15 [−0.27, +0.51] points. The area difference across the common spend range was +0.06 [−0.11, +0.20] points after normalization. These estimates are conditional on the batch schedule. They do not establish real-time API prices.

Keeping the value choices but substituting unaided Phi for panel review improved correct yield by 1.10 [0.56, 1.68] points. Phi took longer per request. This is an exploratory action comparison. The [companion study](../review_or_resample/assessment.md) gives the matched split test with both writers. Before collecting more labels to train a router, validate the action and its utility on new, independently judged cases. Test a fixed-value model against risk and votes alone only where enough assignments can differ. The [annotation package](human/README.md) is ready. No human annotations or [separately budgeted frontier experiments](frontier.md) enter this evidence.
