# What a near-zero change concealed

**Exploratory analysis of the archived generation records.** Intervention D includes both a draft and different instructions. C is the same panel answering independently. Neither the old comparison nor this recount separates those changes. All numbers below concern recorded responses. The endpoints of the [two earlier studies](../review_or_resample/assessment.md) are unchanged.

## 1. More than one in four split decisions moved

Among split votes, 32.23% [31.07, 33.42] changed category between correct, wrong and deferred. A stricter 24.35% [23.34, 25.38] changed from one issued verdict to the other. These are expectations over the original question, writer, starting slots and assignment distribution. Each starting triple and all six allocations stay inside the same source. Repeated assignments are not new questions.

| Per 100 valid splits | C → D | 95% interval |
|---|---:|---:|
| Wrong → correct | 11.10 | 10.19 to 12.01 |
| Correct → wrong | 13.25 | 12.37 to 14.18 |
| Deferred → correct | 3.37 | 2.79 to 3.98 |
| Correct → deferred | 1.47 | 1.29 to 1.67 |
| Deferred → wrong | 2.31 | 1.87 to 2.78 |
| Wrong → deferred | 0.72 | 0.57 to 0.89 |

**When both panels answered**, the two opposing flows contributed −2.15 correct decisions per 100 splits [−3.64, −0.67]. **One-sided answers** contributed +1.90 [1.28, 2.54]. Both use *all splits* as denominator. The net was −0.25 [−1.89, +1.38]. Wrong decisions rose by 3.74 [2.19, 5.32] and deferrals fell by 3.49 [2.56, 4.46]. Additional wrong answers did not come solely from converting nonanswers.

Splits occurred on 18.15% of starts. Per 100 screened inputs the gain was −0.046 [−0.343, +0.250], with +0.679 [0.397, 0.968] wrong and −0.633 [−0.810, −0.464] deferred. Treating an error and a deferral as equally costly conceals that change. These exploratory intervals have a separate resampling seed. In the [registered estimates](../review_or_resample/assessment.md) the corresponding correct interval was [−0.339, +0.245]. Using only the first three slots gave +0.70 [−1.36, 2.77] per 100 splits. The recovered interface gave −2.32 [−3.90, −0.77] per 100 splits. [Recovery](../review_or_resample/predictions/audit.md) changes the task and selectively forces many YES answers.

## 2. Is a wrong draft more influential?

There are two superficially similar questions with opposite answers. Keep the denominators explicit.

- Among issued reader pairs, agreement with an assigned wrong verdict rose by **25.88** points. Agreement with a right verdict rose by **17.77**. The excess was +8.10 [6.04, 10.21]. The starting levels differ, as do the cases that can move.
- Give the right and wrong drafts equal mass within each source, reader and split. Among initially wrong readers the correct draft was followed by a correct decision **66.08%** of the time. Among initially correct readers the incorrect draft was followed by a wrong decision **48.38%** of the time. Spoilage minus repair was −17.69 points [−19.66, −15.70]. These are different initial populations. Neither statistic identifies a psychological asymmetry. For example, a reader right 80% of the time who always copies balanced advice gains 20 points of agreement with right advice and 80 with wrong advice, despite identical copying in both directions.

On exactly the same reader and split, mean correct yield was 82.55% under a uniform correct draft versus 37.33% under a uniform wrong one. That difference includes all content distinguishing the two drafts. Equal exposure gave −3.16 [−4.22, −2.13] individual correct decisions per 100 reader opportunities versus answering alone. The natural 2–1 composition added back 0.60 [0.40, 0.81] for a total of −2.56. These are individual outcomes. Majority voting is nonlinear. See the [identity](retrospective.md).

## 3. Where the changes were concentrated

| Writer | Split frequency | D − C correct per 100 splits | D − C wrong per 100 splits |
|---|---:|---:|---:|
| Qwen | 7.94% | +2.99 [−0.32, 6.28] | +0.65 [−2.61, 3.90] |
| OLMo | 28.37% | −1.16 [−2.84, 0.53] | +4.61 [3.01, 6.21] |

The Qwen minus OLMo change in correct yield on each writer's own splits was +4.15 [0.84, 7.51] points. **Post hoc check.** On the same sources, independently sample a triple for each writer and require both to split. Only 3.10% of joint starts qualified. The gap remained +4.05 [1.31, 6.67]. Different source selection alone is an incomplete explanation. We have only two writers, a selected intersection and many exploratory contrasts. Under the unanimous-start counterfactual, showing drafts changed correct yield by +4.50 [3.54, 5.46] points over the unaided panel. This compares two uses of an intervention on cases where the actual policy would stop. It cannot justify reviewing unanimities.

The task-specific flip rate ranges from about 13% on BoolQ to 28% on SEM-TAB-FACTS. Across Llama, Gemma and Mistral, the right-minus-wrong assigned package gaps were about 27, 42 and 66 points respectively. Unaided competence did **not** provide a stable ordering. On held-out source folds the higher-competence reader had a 2.12-point smaller spoilage rate [−9.76, +0.19 for higher minus lower], dropping to a 0.02-point difference after forced recovery [−4.05, +2.98]. Each reader's spoilage is conditional on its own correct cases. That mix can differ between readers. Rankings can change discontinuously near ties and these descriptive intervals do not support extrapolation to a fourth model.

Showing a draft to one randomly chosen reader changed correct yield by −0.11 points per 100 splits, two by −0.24 and three by −0.25. The all-three change minus three times the one-reader change was +0.08 [−1.28, +1.41]. The data leave the size of a majority interaction uncertain. With only Gemma exposed the panel changed by −1.59 points, with only Mistral by +1.56. Changes to the missing-response rule can affect those results.

## 4. How fragile is the sign?

With the same report weight per source across writers, changing **two strategically chosen references** can reverse the sign of the population correct difference. At ten changes the range is −0.354 to +0.298 points. Independent random reversals at 1%, 5%, and 10% give expected contrasts of −0.039, −0.010, and +0.026 points. These calculations hold actions fixed. The error and correct contributions exchange when a reference flips. Deferral and issued-verdict switches are invariant. Neither calculation estimates the actual error rate. The [human audit](human.md) targets the influential cases without using their labels.

## How to verify

[Full aggregate table](results/transitions.csv) · [Receipts and sensitivity](results/sensitivity.json) · [Methods](retrospective.md) · [Review](reviews/roundtable.md)

In the CSV, choose `equal` on task and writer for the suite. `panel_input` reports contributions from the indicated stratum per 100 screened inputs. `panel_conditional` divides by that stratum's mass. `mass` is the stratum frequency. C and D give correctness-coded decision rates. `issuance_delta` is the one-sided contribution to **correct yield**. The total change in issuance equals minus the change in deferral. Single readers and `pooled` divide by the stratum mass except that `overall_competence` is the all-input correct fraction. A suffix `_both` uses all starts in that stratum, while `_shift` and `_repeat` condition on both issued and assigned correctness. `rescue_if_right_advice` conditions on initially wrong, `spoil_if_wrong_advice` on initially correct, including any subsequent nonanswers in their denominators. All proportions are multiplied by 100. The interval columns are pointwise source percentiles over 10,000 draws. Multiple comparisons and generation noise preclude confirmatory subgroup claims. No ordered draws or individual responses are public.
