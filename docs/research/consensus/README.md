# Does changing presentation make majority votes better and consensus less reliable?

**Development result · 26 December 2026. Stop before external transfer.** We can change a panel's decisions while giving each judge the original and reversed presentation equally often. On the three API judges in DIAL's PandaLM archive, a policy trained for majority agreement scored **84.90%**, versus **84.97%** for one trained to minimize unanimous mistakes. The latter's small lead is uncertain. The reason to stop is stronger than an inconclusive fit. Even with the answers in hand, the best possible spread at the independent rule's unanimity rate is **0.71 percentage points** on these 385 comparisons.

[Plan before inspecting votes](plan.md) · [Calibration before assessment](fit.json) · [All seven criteria](decision.json) · [Raw-text recount](certificate.csv) · [Limit at any coverage](bounds.md) · [Review costs and the role of one judge](review.md) · [Log](../log.md)

**A practical caution.** On the open panel, a fitted ordering rule beat independent randomization by 4.49 points. A single shared coin beat the same baseline by 4.95. The [exploratory decomposition](review.md) shows why the result largely reflects following one member. Shared order sent 85 more comparisons per 1,000 to review. The API panel had no clear corresponding majority gain.

## What changed

On every comparison, each judge gets a fair coin for which answer is shown first. The coins can be coordinated. For example, the first two judges might see the same order and the third the opposite. We compare mixtures of the four relative orders. The probabilities of each judge seeing each answer first stay exactly the same **on every item**. A judge's expected agreement therefore stays fixed. The panel can change because different votes now occur together.

Three judges vote. If all agree, a hypothetical system accepts the answer automatically. Otherwise a human reviews it. Let **M** be the fraction of majorities agreeing with the reference, **U** the fraction unanimous, **W** the fraction of all cases that are both unanimous and wrong, and **S** the sum of the three judges' individual agreements. With binary decisions and a decisive reference, counting 0, 1, 2 or 3 correct votes gives

$$ M = S - 1 - U + 2W. $$

At fixed S and U, a two-point increase in majority agreement necessarily adds ten wrong unanimous decisions per 1,000 inputs. This is arithmetic. The empirical questions are **how much the panel can move** and **whether the fitted policies preserve coverage on new questions**. When coverage changes the identity is $\Delta M = 2\Delta W - \Delta U$. The error rate among accepted decisions is $W/U$ when $U>0$.

## Results on different questions

The contrast is the majority-focused fit minus the consensus-focused fit. Brackets show the central 95% of 2,000 paired resamples with refitting by whole question. These are descriptive sensitivity ranges for this archive. Agreement is with the recorded human choice. A point is one percentage point.

| Assessment subset | Complete cases | Majority difference, points | Unanimity difference, points | Extra unanimous errors per 1,000 |
| --- | ---: | ---: | ---: | ---: |
| API trio, primary | 385 | −0.079 [−1.074, +1.135] | +0.333 | +1.27 [−4.82, +7.05] |
| Open-weight trio, check | 434 | +0.303 [−0.764, +1.230] | −0.863 | −2.80 [−7.89, +1.77] |

The primary fit missed five of seven criteria. The open-weight check missed all seven. On the API trio, the error percentage among unanimous answers rose from 6.44% to 6.63%. That rise accompanied a higher rate of automatic acceptance and slightly *lower* majority agreement. The two trios retained different cases. Subtracting their numbers would confound panel composition with missing or tied judgments.

A separate operational analysis uses all 497 assessment comparisons with a decisive human preference. It defers if any **requested** vote is missing or tied. The API fits returned a majority on about 85.06% of cases. Among those answered, the agreement difference was −0.131 points [−1.194, +1.042]. The increase in wrong unanimous decisions was 1.28 per 1,000 [−4.57, +6.73]. The binary counting identity does not apply after policy-dependent deferral.

[Policies, coverage and conditional risks](policies.csv) · [Audit variation and joint resampling](contrasts.csv) · [Achievable spreads](attainable.csv)

## What if we knew every answer?

Take only the assessment cases with six decisive recorded votes and a decisive human choice. Hold unanimity at the rate from giving each judge an independent fair coin. Compare any two mixtures that use one global distribution over orders.

| Panel | Cases affected by order | Largest spread if we could choose the reference labels | Spread with actual labels | Most a policy could gain over independent |
| --- | ---: | ---: | ---: | ---: |
| API | 92 / 385 | 8.00 points | 0.707 points | 0.209 points |
| Open-weight | 152 / 434 | 1.125 points | 0.530 points | 0.268 points |

For the API panel, moving between the actual worst and best mixtures at equal coverage adds 4.154 points of expected agreement on comparisons it helps and loses 3.447 on those it hurts. That leaves exactly $7/990$ of all cases. The first column of spreads allows arbitrary binary reference labels and a different optimizing pair. It measures opportunity, with no prediction about where real answers fall.

These are **finite-sample limits** for global mixtures on a fixed table. They are not confidence limits on a new dataset. They do not cover order choices made separately for each problem or a caller who can observe all six answers before choosing three.

**Does the target matter?** A [post-result calculation](bounds.md) lets both rules choose any common rate. The largest spread rises to 0.779 points on the API trio and 0.817 on the open trio. Even eliminating the constraint on coverage cannot produce both target effects at once in these tables. Eight rows of counts suffice to check that conclusion.

The [mathematical note](theory.md) derives the largest possible effect in constructed populations with fixed pairwise correctness and unanimity. The measured limits above apply to the actual recorded ballots.

## Data and safeguards

- [DIAL](https://huggingface.co/datasets/CSML/DIAL/tree/425d3151702327c9523a183487cff05e2fd9486b/pandalm) by Cai, Fan, Chen and Du provides recorded judgments on PandaLM in both orders. We used version `425d315`. The [label-free inventory](screen.json) covers 41,213 responses across 22 judge configurations and 945 comparisons. The [1,540 overlapping trios](screen.csv) are descriptive. Only two prespecified trios were evaluated with human references.
- The primary panel uses Claude Haiku 4.5, Gemini 3.1 Flash Lite and GPT-4.1 nano. The check uses Llama 3.3 70B, Mistral Small 3.2 24B and Qwen3 30B A3B. [Missingness and parsing](checks.csv) are reported for every configuration. All six focal judges' available responses followed the requested choice and confidence format.
- We grouped the 945 comparisons by 164 distinct normalized question texts. The pilot contained 65 questions and 393 comparisons. We fitted each policy in 4,096 draws of 25 disputed comparisons and evaluated the resulting mixtures on 99 other questions with 552 comparisons. Tied human references cost an audit but contributed no fit target. There were 55 tied assessment references. Each joint resample uses 32 fresh pilot audits. No refit failed.
- Screening both orders costs six attempted judgments per comparison. A fixed panel would request three at use. A single would request one. The archive lets us inspect counterfactuals that would be unavailable to that deployed panel. No additional inference was purchased.
- This is a development check of recorded choices. A single reply per order mixes order effects with request variation. The archive supplies generated verdicts, but lacks paired first-token logits for testing the [forced-choice scoring concern](https://arxiv.org/abs/2610.00054). The [county pilot](../order-assignment/README.md) already stopped on its own controls. No new county evaluation, second DIAL benchmark, or held-out training endpoint was scored.
- The investigator supplied the identity, a three-member construction and diagnostic code developed in another AI session. Lead Codex implemented the verification, development comparison and extensions. A second implementation reconstructed every pilot fit and policy score from raw generated text. Independent external evaluation remains outstanding. [Research provenance](../log.md) includes checksums and the single exposed Arena preview.
