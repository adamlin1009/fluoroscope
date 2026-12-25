# When extraction swaps the two answers

**Exploratory follow-up · 25 December 2026 UTC** · [Plan](plan.md) · [Replay both studies](README.md) · [Vector figure](results/isolation.pdf)

The [earlier pilot](../centered/results.md) supplied the task name separately when asking the model for two numbers. Here we also asked models to find that task in the claim. Gemma and Qwen often returned the right two numbers in the wrong order. That makes a deterministic comparison produce the wrong verdict. A separate intervention, handing the direct verifier just the requested column, gave the strongest results for both models.

## How much assistance was necessary?

We reused the same [29 AI-screened table excerpts](../centered/sources.md). A success requires **both** rejecting the original false claim and accepting it after exchanging just the requested values. Each paper contributes two orders for 58 pairs of decisions. Each comparison uses the same papers, with paper-level uncertainty. There are no fresh papers in this study.

![Joint edit accuracy by procedure and model for both row arrangements](results/isolation.png)

[Success counts](results/measurements.csv) below show the randomized row assignment first and its mirror second. With only the requested column, the two outside orders collapse. The count shows each of 29 unique edit tests twice to retain the denominator. The final row reuses earlier extractions, shared across opposite claims.

| Procedure | Qwen3-8B | Gemma 2 9B IT | Llama 3.1 8B Instruct |
| --- | ---: | ---: | ---: |
| Full table, new direct run | 15 · 21 | 8 · 10 | 12 · 15 |
| Full table, explicitly repeat the target | 11 · 14 | 10 · 10 | 14 · 12 |
| Supply the requested column alone | 52 · 58 | 56 · 58 | 30 · 30 |
| Copy from the claim, compare in code | 25 · 26 | 37 · 40 | 56 · 56 |
| Copy using separate task name, compare in code | 49 · 46 | 57 · 58 | 58 · 58 |

**Predictions.** In the main seating, removing the other two columns improved joint accuracy by [63.8 percentage points for Qwen and 82.8 for Gemma](results/effects.csv) with 95% paired paper intervals of [48.3, 77.6] and [70.7, 93.1]. Both cleared the predicted 20-point gain. The advantage over the reminder was 70.7 [55.2, 84.5] and 79.3 [65.5, 91.4] points. The reminder changes more than one word, and removal changes prompt length and token positions. This comparison does not isolate attention or establish why the reduced table helps.

**Failed prediction.** Claim-based copying passed 95% coverage in all models and seatings but failed the 80% joint accuracy prediction on Qwen and Gemma in both seatings. Compared with copying from a separately named task, [main joint accuracy fell](results/effects.csv) by 41.4 [24.1, 58.6] and 34.5 [19.0, 50.0] points. Even though it performed better than direct verification on average, its [true approvals](results/measurements.csv) on the edited cases fell from 49 to 33 of 58 for Qwen and 46 to 40 for Gemma. Llama's pattern differed. With the requested column alone, it accepted just 30/58 edited truths. Claim-based extraction accepted 57/58, with 56/58 successful pairs. These are single checkpoints.

## Why did extraction fail?

**Post hoc.** A large number of exact reversals motivated matching each claim with its row-swapped twin. Both prompts request table row order. The same method appears first in the claim in both prompts. Only the row order changes. We looked for the two target values in the opposite order, keeping all other responses in the denominator.

| Checkpoint | Reversed when named method in row 1 | Reversed when in row 2 | Increase in points, 95% paper interval | Correct in row 1 → reversed in row 2 |
| --- | ---: | ---: | ---: | ---: |
| Qwen | 0/232 | 76/232 | +32.8 [21.6, 44.4] | 68 |
| Gemma | 0/232 | 123/232 | +53.0 [40.9, 64.2] | 121 |
| Llama | 0/232 | 2/232 | +0.9 [0, 2.2] | 2 |

The [matched analysis](results/ordering.csv) has eight claim pairs per paper. All 201 reversals occurred with the first-mentioned method in the second row. Neither outside column in displayed order matched any reversed reply. Eight replies also matched another column in reverse. The separately named extractor had zero exact reversals on the corresponding decisions. It saw no claim and used different wording. This comparison cannot tell us whether the error arises when locating the value, assigning it to a method, interpreting the instruction or ordering the output.

**Concrete example, selected after inspection.** The [source paper](https://arxiv.org/html/2512.01707v4) reports Past accuracy of 0.398 for the visual prompt and 0.423 without gaze. Our claim says the visual prompt did better. It is false. The two [Gemma replies](observations/gpu/gemma.jsonl) have IDs `032-main-false-early-implied` and `032-mirror-false-early-implied`.

| First row | Correct row-ordered output | Actual output | Program verdict |
| --- | --- | --- | --- |
| Visual prompt | 0.398 then 0.423 | 0.398 then 0.423 | NO |
| Without gaze | 0.423 then 0.398 | 0.398 then 0.423 | YES |

The numeric content alone would pass an unordered check in both cases. Every method–value assignment matters.

## Repeatability and scope

The [literal prompt audit](../../../scripts/audit_isolation.py) independently reproduced the outcomes for the new procedures. A separate Codex review paired literal claims and tables to verify the reversal counts. The [full-table repeat](results/repeat.csv) changed 1 of 464 Qwen, 3 of 464 Gemma and 4 of 464 Llama verdicts despite exact input-token matches. Batch composition differed. We retained both runs and compare interventions to the new full-table run. The primary pilot stays unchanged. No [top tokens outside YES or NO](results/choices.csv) occurred on direct prompts. Exact score ties went to NO.

A second [L40S worker](observations/gpu/summary.json) ran 4,698 requests in 303.1 seconds including preparation. The client timed out waiting for the last log lines after scoring. The [downloaded receipt](observations/gpu/complete.json) matched and all 1,392 generated answers decoded locally to their recorded text. [Billing observations](observations/cloud.json) cover the workspace and can lag completion.

These results concern compact, selected comparisons with the metric direction and method identities already available to the program. Human eligibility review, natural claims, larger tables and robustness across output instructions remain open. The hosted verifier was outside this follow-up. A general claim about the internals of these models or the reliability of real scientific review would go beyond these observations.
