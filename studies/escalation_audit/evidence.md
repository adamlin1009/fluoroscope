# EA1 · What the recorded votes show

[Decision](README.md) · [Estimator](method.md) · [Locked comparison](contest.md) · [Rebuild](reproduction.md)

These are **retrospective comparisons of recorded task solvers**. No task required new generations. A panel automatically issues the shared answer only if all required votes are valid and agree. We count **new minus old wrong automatic releases per 1,000 incoming items**. Negative favors the replacement. This loss excludes the cost or accuracy of human review. The evaluator with all keys can compute it directly. The simulated service sees only its assigned votes and a key on referral. [Population, grouping and parsing](population.md) · [ProEval records](https://github.com/google-deepmind/proeval/tree/2b8fbcfb1a8262c1acccb10fa1f2d4707a2d2296/data)

## Supplied pilots

Both supplied 10,000-allocation runs reproduced byte for byte. A second implementation matched all 124 scalar checks. The same inputs are reused on each draw.

| Development bank | StrategyQA | MMLU |
|---|---:|---:|
| Distinct inputs | 1,603 | 1,534 |
| Wrong releases if always old / new / two-person link | 195 / 170 / 216 | 166 / 125 / 209 |
| Full change | −15.60 | −26.73 |
| First estimate / mean over assignments | −43.30 / −15.80 | +36.57 / −26.66 |
| Exact assignment SD, bridge / paired subset | 23.67 / 8.57 | 33.70 / 9.79 |
| Bridge correct decision / wrong / unresolved (%) | 8.16 / 0.32 / 91.52 | 10.49 / 0.20 / 89.31 |
| Calls, bridge / paired | 4,275 / 4,272 | 4,091 / 4,086 |
| Expected referrals on bridge design (of which link) | 344.10 (83.28) | 751.48 (173.55) |
| Paired changed actions to label (of which automatic conflicts) | 217.64 (12.44) | 263.70 (5.77) |

The paired audit runs both endpoints on 712 or 681 randomly selected inputs. Common referrals need no answer for the difference. The pilot's intermediate panel released more mistakes per arrival than **either** endpoint on both tasks. [Pilot checks and raw denominators](reviews/recount.md)

## Three additional tasks and six different models

The [role lock](population.md) selects Claude 3.7 Sonnet, GPT-5 and Gemini 2.5 Pro, compared with Claude 4.5 Sonnet, Gemini 3 Pro and GPT-5.2. These are archive column labels. “New” indicates the replacement, without a temporal or provider claim. The three tasks contain 4,019 inputs in 3,511 source groups. No row was filtered for performance.

| Task | Inputs / sources | Released old → new | Wrong old → new | Error among releases | Change per 1,000 arrivals [95% interval] |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1,319 / 1,319 | 1,273 → 1,285 | 20 → 22 | 1.57% → 1.71% | +1.52 [−3.03, +6.07] |
| SVAMP | 700 / 467 | 672 → 682 | 14 → 12 | 2.08% → 1.76% | −2.86 [−10.06, +4.18] |
| GQA | 2,000 / 1,725 | 718 → 971 | 131 → 164 | 18.25% → 16.89% | **+16.50 [+4.51, +28.15]** |

On GQA the replacement released 253 more answers, 220 more correct and 33 more wrong. The observed error fraction among releases fell by 1.36 percentage points [−3.88, +1.07]. Its direction is uncertain. [Full counts](results/panels.csv) · [Pointwise 5,000-draw paired source bootstrap](results/estimates.csv)

With equal task weights the difference was +5.05 [+0.09, +9.78]. The lower limit is sensitive to simulation error. A [50,000-draw check](supplement.md) gave [+0.22, +9.84]. An alternative prespecified roster on the same cases gave +3.60 [−2.38, +9.38]. These intervals hold tasks and models fixed. GQA dominates the average. No multiplicity-adjusted population claim follows.

![Change in wrong releases, precision of the competing estimators and incremental wrong releases during an audit](results/figures/replacement.png)

[Vector figure](results/figures/replacement.pdf) · [Independent numerical recount](reviews/turnover.md)

## One panel per source versus two panels on a sample

The common ceiling here is three expected vote requests per available input. The supplied link uses about 2.67. The fitted comparison uses all 20 triples, one per source. Pairing spends six calls on selected inputs, none on unsampled sources. The two settings impose different access limits.

| Exact assignment SD per 1,000 | GSM8K | SVAMP | GQA | Mean task SD | SD of equal-task estimate |
|---|---:|---:|---:|---:|---:|
| Supplied link | 9.37 | 14.71 | 29.45 | 17.84 | 11.41 |
| Fitted pair scores | 5.13 | 7.19 | 18.11 | 10.14 | 6.72 |
| Balanced pair scores | 4.98 | 6.72 | 18.50 | 10.07 | 6.77 |
| Fitted allocation only | 4.91 | 6.60 | 18.40 | 9.97 | 6.72 |
| Direct paired subset | 2.15 | 3.51 | 6.14 | 3.93 | 2.46 |

These SDs hold the bank fixed. The last column combines variances across independent lotteries. The advantage comes chiefly from using overlapping pairs. Fitting the extra coefficients gave little further benefit. Matching the **lower pilot call budget** gives link / fit / direct SDs of 9.37 / 5.49 / 2.40, 14.72 / 7.73 / 3.92 and 29.45 / 19.33 / 6.86 respectively. Averaging those three SDs at that lower ceiling gives 17.85 for the original link, 10.85 for the fitted design, 10.77 for the unfitted balanced version and 4.39 for direct pairing. [All allocations, sampling SEs and estimates](results/assignment.csv)

### What one allocation would decide

Across 5,000 assignments the service uses a nominal 95% normal interval, choosing only when it excludes zero. Bias is the signed Monte Carlo mean minus fixed-bank truth. MAE is mean absolute error. Regret counts excess mistakes per 1,000 under a default of keeping old on indecision. It excludes harm from running the audit. The probability columns sum to 100% within rounding.

| Task and design | Bias | MAE | Correct % | Wrong % | Inconclusive % | Regret |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K · link | +0.04 | 7.51 | 3.88 | 1.48 | 94.64 | 0.022 |
| GSM8K · fitted | −0.01 | 4.10 | 3.34 | 0.92 | 95.74 | 0.014 |
| GSM8K · paired | +0.00 | 1.64 | 2.42 | 0.00 | 97.58 | 0 |
| SVAMP · link | +0.12 | 11.71 | 3.68 | 1.18 | 95.14 | 2.752 |
| SVAMP · fitted | +0.07 | 5.74 | 3.96 | 0.60 | 95.44 | 2.744 |
| SVAMP · paired | −0.02 | 2.69 | 1.54 | 0.00 | 98.46 | 2.813 |
| GQA · link | −0.47 | 23.72 | 7.26 | 0.52 | 92.22 | 0.086 |
| GQA · fitted | −0.29 | 14.56 | 12.26 | 0.18 | 87.56 | 0.030 |
| GQA · paired | −0.15 | 4.92 | 45.26 | 0.00 | 54.74 | 0 |
| Always inconclusive | — | — | 0 | 0 | 100 | 0 / 2.857 / 0 |

Small empirical biases are compatible with simulation error. A zero in the wrong-decision column describes these draws only. The unbiasedness argument requires stable roles. Lower SD does not guarantee more conclusive answers under conservative intervals. [Independent review](reviews/validation.md) found **25.05% false declarations** on a constructed clustered null. Do not use those normal intervals as deployment guarantees. Exploratory [finite-batch tests](batch.md) raise GQA correct decisions from 2.36% to 24.24% under separate independent half-sampling, with directional error control. They use a different lottery from this table.

### Work required

Figures below average the actual integer allocations over source assignment. All screening votes count. A referral costs one illustrative unit and a call 0.01. These price assumptions preceded the replay. No common token or latency trace for these ProEval calls was used.

| Task and design | Groups | Expected inputs | Calls | Labels | On intermediate panels | Extra automatic conflicts | Units |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K · link | 1,319 | 1,319 | 3,518 | 34.01 | 7.32 | 0 | 69.19 |
| GSM8K · fitted | 1,319 | 1,319 | 3,957 | 38.97 | 24.30 | 0 | 78.54 |
| GSM8K · paired | 659 | 659 | 3,954 | 18.99 | 0 | 0 | 58.53 |
| SVAMP · link | 467 | 700 | 1,867.67 | 20.68 | 5.31 | 0 | 39.35 |
| SVAMP · fitted | 467 | 700 | 2,100 | 23.45 | 15.02 | 0 | 44.45 |
| SVAMP · paired | 233 | 349.25 | 2,095.50 | 12.97 | 0 | 0 | 33.93 |
| GQA · link | 1,725 | 2,000 | 5,333.33 | 956.67 | 186.33 | 0 | 1,010.00 |
| GQA · fitted | 1,725 | 2,000 | 6,000 | 1,151.50 | 727.86 | 0 | 1,211.50 |
| GQA · paired | 862 | 999.42 | 5,996.52 | 272.34 | 0 | 4.00 | 332.31 |

The last two label categories are included in the total. The paired audit pays only for changed actions, allowing a reference on either panel's referral and paying separately for automatic conflicts. It excludes the cost of serving unsampled items. If only a single live referral supplies a key, some one-sided changes also need exceptional labels or probability weighting.

On **all** GQA inputs, pairing costs 12,000 votes plus 545 labels, or **665** units. It beats the link's 1,010 units when a vote costs less than 0.06175 labels. If humans must resolve every joint referral as well, add 887 labels to reach **1,552** units. Under retrospective price matching to the link, paired SDs are 1.79, 2.99 and zero, with zero possible because the GQA comparison fits in full. Its fresh-source SE remains 6.13. The matching uses realized review frequencies for planning. [Resources and access assumptions](results/resources.csv)

**Alternative designs.** On GQA under the three-call ceiling, fitting the original link allocation gave SD 30.85 and weighting nine links with their covariance gave 30.32. Randomly auditing 10% of automatic decisions gave 36.53, or 34.74 after adjustment. Active, weighted purchase on paired changes used 137.07 labels for SD 9.53. At a call price of 0.001 labels this active rule beat labeling all changes on the GQA variance–price product (0.0185 vs 0.0210). At 0.01 it lost narrowly (0.0255 vs 0.0250). Sampling every changed action is not universally optimal. [Price sensitivity](results/efficiency.csv) · [Integer-quota caveats](reviews/validation.md)

## Can we decide without exceptional labels?

On GQA the separate endpoint margins alone allow **−338 to +479.5** errors per 1,000 in the unrestricted model. If both panels can be logged and a referral by either supplies a key, 537 one-sided decisions give a net +36 errors. Only eight conflicting releases remain unobserved. Even assigning all eight to favor the replacement leaves +28 in 2,000. The [fixed-bank range](results/identified.csv) is **+14 to +22 per 1,000**. The complete scorer finds +33 in 2,000. One conflicting case is wrong on both sides. Neither math bank has an automatic conflict. The direction of all three recorded comparisons can thus be determined under this paired access rule without any special labels. That conclusion is about the batches. It does not turn the math signs into reliable population differences.

For **live** auditing, compare the assigned policy with redirecting only the mixed traffic equally to the original endpoints. At locked fractional probabilities the single link adds **36.92 [32.21, 41.79]** wrong GQA releases per 1,000 and the fitted design adds **4.31 [1.87, 6.70]**. In an exploratory uniform half-mixed design the cases that both endpoints would have referred contribute +8.93, partially offset by −5.42 elsewhere. The net is +3.51 [1.59, 5.37]. These are counterfactual regroupings of recorded votes. [Traffic](results/traffic.csv) · [Failure decomposition and safeguards](protection.md) · [Extra calls on referral](supplement.md)

## How large is a well-powered comparison?

![Probability of an inconclusive or wrong decision versus total calls and illustrative total price](results/figures/decision_cost.png)

[Vector figure](results/figures/decision_cost.pdf) · [Plotted values](results/curves/points.csv) · [Horizon checks](results/curves/horizons.csv)

These are **planning scenarios** on two development laws reweighted to ±10 per 1,000. Each curve takes the less favorable probability separately across tasks and signs. The rows need not describe the same law and should not be added. Normal planning uses nominal 96% intervals. Solid curves use exact independent-source 95% procedures. The unit budget covers evaluation work only.

| Design | Independent inputs at screened horizon | Minimum correct % at target | Maximum error % including null |
|---|---:|---:|---:|
| Original link | 178,000 | 83.97 | 4.38 |
| Fitted 20 triples | 72,000 | 84.44 | 4.70 |
| Balanced 20 triples | 82,000 | 84.05 | 4.44 |
| Eight uniform triples, dense sign | 140,000 | 80.01 | 4.95 |
| Sparse sign, alternative weights | 111,000 | 84.87 | 4.84 |
| Paired sign | 11,000 | 85.53 | 4.59 |

[Screen](results/gates.csv) · [Zero, ±5, ±10 and ±20 scenarios](results/simulations.csv). The first three rows give conservative per-cell Monte Carlo bounds from 10,000 draws each. The last three are enumerated. These are chosen horizons, not all minimum sample sizes. Only the dense design has the displayed worst-law guarantee without an activity assumption. [Reweighting](results/transport.csv) the GQA case law at both target signs gives at least 87.54% correct for the link and 87.98% for the fitted rule under independent arrivals. Reweighting with fixed nonzero frequencies cannot produce the target on either math bank. The actual nonzero counts are only 8/1,319 and 6/700. No new trial occurred.

## Attempts to reverse the conclusion

* **Broken roles.** Simulating a missing last vote on 5% of intermediate assignments shifts the SVAMP fitted estimate by +4.57 per 1,000, reversing the sign in expectation. A cloned no-change comparison shifts by +4.58. [Missing labels, archive-order assignment and biased keys](results/stress.csv) are synthetic perturbations. Even equal visible logs can hide opposite rankings under [role drift](reviews/identification.md).
* **Wrong keys.** Erasing the full contrast takes adversarial edits to at least 29 GQA image groups, two GSM8K sources or one SVAMP story. The [flag reconciliation](sensitivity.md) finds discrepancies even in archived per-model accuracy flags. On the 1,500 Jigsaw inputs the change is −88.00 [−103.33, −73.33] under a thresholded toxicity proxy. Moving the equality convention changes 174 valid vote scores. Keep this [subjective stress](results/jigsaw.csv) separate.
* **Shared roles.** On 7,647 previously opened Fluoroscope inputs in 7,617 groups, retaining Llama and Gemma and replacing Mistral by Phi gives −7.52 [−13.16, −1.55] across five equally weighted tasks. Effects range from −33.50 on RuleTaker to +8.15 on SciTail. This exploratory comparison uses only four unaided responses and cannot test full turnover. The [matched estimator comparison](shared.md) found a free correction for this partial replacement. Suppressing errors when the shared votes already preclude release captured 78.0% of the assignment variance reduction of an extra query under independent coins and 67.9% at fixed quotas. [Archived calls, tokens, timings and retries](results/archive/archive_usage.csv) · [Deferred requests](supplement.md)
