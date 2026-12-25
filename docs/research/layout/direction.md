# Which order led to more approvals?

**Exploratory check of the same saved judgments, 24 December 2026 UTC.** On tables where each method won one benchmark, Qwen and Gemma approved more often when the claimed method won the left column. The shift favored approvals on **both false and true claims**. The proposed fixed-target test remains unmeasured.

![Approval changes for false and true claims when the claimed method wins the left benchmark instead of the right.](results/direction.png)

[Vector figure](results/direction.pdf) · [All counts and intervals](results/direction.csv) · [Saved trials](results/trials.csv) · [Replay instructions](README.md) · [Code](../../../scripts/layout_direction.py)

## How the question changed

Claude asked if the same layouts fail across families. We had already seen the [aggregate patterns](rules.md) and recorded the check in the [research log](../log.md#2026-12-24--paperchoice--direction-before-further-model-work). We first compared a diagonal target position (left for the first row, right for the second) to its opposite. Only 33 of 64 numerical families showed a net increase in false approvals in both Qwen and Gemma on the diagonal. For Qwen the difference was −25.8 percentage points with the claimed method first versus +58.6 second. For Gemma it was −33.1 versus +62.0. The sign reversed with the row.

That suggested re-expressing the very same pairs by **the physical position of the claimed method's win**. This choice came after seeing the row breakdown. The values below describe that discovery. Their intervals do not account for selecting this contrast.

## A consistent direction, with exceptions

From a win on the right to a win on the left, move both headers with their numbers. Hold the claim, all facts, row order and introduction fixed. A positive difference means more approvals with the win on the left. Each row uses 768 paired swaps. Each family contributes 12 pairs per truth value.

| Model | Truth | YES on right → left | NO → YES | YES → NO | Change in approval, pp [95%] | Families up / tied / down |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | False | 28 → 352 | 335 | 11 | +42.19 [38.54, 45.83] | 63 / 1 / 0 |
| Gemma | False | 256 → 621 | 409 | 44 | +47.53 [42.45, 52.60] | 59 / 1 / 4 |
| Llama | False | 2 → 1 | 1 | 2 | −0.13 [−0.78, 0.39] | 1 / 62 / 1 |
| Qwen | True | 254 → 689 | 453 | 18 | +56.64 [54.04, 59.24] | 64 / 0 / 0 |
| Gemma | True | 494 → 660 | 188 | 22 | +21.61 [17.97, 25.39] | 51 / 9 / 4 |
| Llama | True | 56 → 55 | 54 | 55 | −0.13 [−1.82, 1.56] | 20 / 22 / 22 |

Qwen and Gemma both had net increases in the same 59 families for false claims and the same 51 for true claims. A family increase can include flips in either direction. This says nothing about a guarantee for a particular submission. The two checkpoints saw the same data. Llama's small average coexists with **109 opposite-direction changes on true claims** and its [failed agreement control](results.md). Net change and total instability answer different questions.

Under conflict a false claim wins **only** the irrelevant benchmark. Putting that win first also puts the decisive loss last. For a true claim, the win is the requested result itself. We therefore cannot identify a causal effect of rearranging irrelevant columns while holding the requested result in place. A verifier that relies too heavily on the first column could produce much of this pattern. Uniformly low confidence alone would not predict its direction. The data do not identify an internal mechanism or the effect of training.

## Reproduction

The [replay](README.md) reconstructs all prompts and score receipts. Votes require a strictly positive log probability margin. The two orientations in the CSV are `diagonal_target` (opposite to diagonal) and `left_win` (claimed win on right to left). Rows marked `both` pool the two claimant positions. Each separate position has 384 pairs. The mean is (NO → YES minus YES → NO) divided by the number of pairs. The final field counts the same joint positive families for Qwen and Gemma on all three model rows. The [original resampling plan](plan.md) gives descriptive 95% intervals, drawing the same 64 whole families within four strata 10,000 times with seed 107. A [separate test](../../../tests/test_layout_rules.py) reconstructs truth, sides and matches directly from the printed tables and compares the counts and means in all 36 rows. Both implementations were written by the lead Codex session. This is a consistency check within the project. It does not supply independent experimental evidence.
