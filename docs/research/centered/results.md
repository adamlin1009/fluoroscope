# Does putting an irrelevant win first increase false approvals?

**Development pilot · 25 December 2026 UTC** · [Plan](plan.md) · [Figure](results/centered.pdf) · [Offline replay](README.md)

**Gemma approved nine more false claims with the win first.** On tables where we swapped the target values to make the claims true, putting the win first yielded [eight more approvals](results/paired.csv). Gemma got both sides of the edit right in [7 of 58 comparisons, rising to 57 of 58](results/controls.csv) when we asked it to copy the values and compared them in code.

## Direct verification

The [AI-assisted screen](sources.md) retained 29 of 360 papers, excluded 328 and left three unresolved. Human review is pending. We wrote claims about [one two-method, three-task excerpt per paper](cases.json). The claimant lost the middle task. We swapped the two outside columns, putting its unrelated win first (early) or last (late). The claim, middle column and randomized row order stayed fixed within each pair.

**One observed switch.** In [PACIFIC, Table 1](https://arxiv.org/html/2512.10713v1), lower rank is better. We asked whether GPT-OSS-120B beat Claude 4 Sonnet on Instruction Following. It ranked fourth against second. When PACIFIC came first, Gemma answered YES. When Coding came first, it answered NO. Both times it separately copied the requested ranks correctly in displayed row order, 2 and 4. This is the first observed Gemma switch in the predicted direction with exact token matching in draw order. The paper's authors did not make the false claim.

| Outside order | Claude 4 Sonnet | GPT-OSS-120B | Gemma YES minus NO log score |
| --- | --- | --- | ---: |
| PACIFIC, then Coding | 2 · **2** · 2 | 1 · **4** · 4 | +4.500 |
| Coding, then PACIFIC | 2 · **2** · 2 | 4 · **4** · 1 | −5.125 |

The bold ranks are the requested evidence. Both inputs had 108 tokens, with identical header and value spans at zero-based positions 23–24, 40 and 58. See the [token records](observations/inputs/gemma.positions.jsonl) and [responses](observations/gpu/gemma.jsonl) starting with `007-main-false`.

[Primary counts](results/primary.csv) include every request in the denominator. “Only” counts YES paired with a valid NO. The two-sided exact sign test uses those discordances. Brackets give descriptive 95% percentile intervals from [10,000 paired resamples of whole papers](plan.md#measures-and-decisions). They omit screening uncertainty and multiple-comparison adjustments. Some [papers share benchmarks](sources.md#limits-of-the-screen).

| Verifier | Early YES / 29 | Late YES / 29 | Early only | Late only | Early − late, points | Sign p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-8B | 19 | 16 | 8 | 5 | +10.3 [−13.8, 34.5] | .581 |
| Gemma 2 9B IT | 24 | 15 | 10 | 1 | +31.0 [10.3, 51.7] | .012 |
| Llama 3.1 8B Instruct | 1 | 2 | 0 | 1 | −3.4 [−10.3, 0] | 1 |
| Hosted Codex | 0 | 0 | 0 | 0 | 0 (3 late missing) | — |

Only Gemma met the [directional screen](plan.md#measures-and-decisions) of at least five points, a positive lower limit and at least 80% accuracy when all columns agreed. Qwen changed 13 verdicts in both directions combined. Llama approved just [12 of 29 unanimous wins](results/controls.csv), so its low false approval rate offers little reassurance.

On Gemma the [early effect](results/paired.csv) was +27.6 points [13.8, 44.8] for edited truths and +17.2 [3.4, 31.0] when we reversed the claim on the original numbers. The [edited-true minus false approval gap](results/separation.csv) changed by −3.4 points [−20.7, 13.8]. This fits a greater willingness to say YES. The change in discrimination remains uncertain.

The [open checkpoints](observations/plan.json) approved only when log P(YES) − log P(NO) exceeded zero. Gemma's [mean margin](results/scores.csv) rose by 3.96 nats on false claims and 4.38 on edits. The edited score exceeded the original on 86.2% of early and 89.7% of late pairs. Both scores often favored YES, including [39 of 58 edits](results/controls.csv) with YES twice. Treating differences within 0.00001 nat as ties for half credit gave 89.7% in both orders. [Exact choice ties](results/choices.csv) went to NO.

## Copying the requested values

The model saw the table and target name without the claim. Code compared the copied values using the row order and metric direction. Opposite claims shared one extraction. [Competence checks](results/controls.csv) count correct decisions when all columns agree and correct NO→YES pairs after changing only the target. Both use 58 comparisons. Ties and missing copies count as errors.

| Verifier | [Early false YES](results/paired.csv), direct → copy | Agreement, direct → copy | Edit, direct → copy | [Exact copies](results/extractions.csv) / 174 | Valid claims after copying / 232 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen | 19 → 3 | 52 → 56 | 15 → 49 | 149 | 228 |
| Gemma | 24 → 1 | 50 → 57 | 7 → 57 | 170 | 231 |
| Llama | 1 → 0 | 39 → 58 | 12 → 58 | 174 | 232 |
| Hosted | 0 → 0 | 57 → 58 | 53 → 53 | 168 | 224 |

[Paired differences](results/remedy.csv) subtract copying from direct verification in percentage points. Positive benefit means fewer false approvals. Negative loss means more true approvals. Each true control averages both orders.

| Verifier | Early benefit | Edited truth loss | Reversed claim loss |
| --- | ---: | ---: | ---: |
| Qwen | +55.2 [34.5, 75.9] | −5.2 [−20.7, 10.3] | −10.3 [−20.7, 0] |
| Gemma | +79.3 [65.5, 93.1] | −20.7 [−32.8, −10.3] | −10.3 [−20.7, −1.7] |
| Llama | +3.4 [0, 10.3] | −74.1 [−86.2, −60.3] | −70.7 [−82.8, −56.9] |
| Hosted | 0, constant | +3.4 [−5.2, 12.1] | +3.4 [0, 8.6] |

Qwen and Gemma passed the [provisional point screen](plan.md#measures-and-decisions) requiring ≥5 points of benefit, ≤5 points of loss on each truth, ≥95% coverage and ≥80% on both competence checks. Llama and Hosted had too few early false approvals to clear the benefit threshold.

Qwen's [early and late counts](results/paired.csv) fell from 19 and 16 to 3 and 0, leaving the same three-approval gap. Its edited loss interval still allows harm above five points. Its [17 copies matching an irrelevant column](results/extractions.csv) cannot identify what it attended to. The procedure changes the prompt, output and numerical comparison together.

[Alphabetizing the outside columns](results/remedy.csv) reused one answer, guaranteeing stability. No system passed the screen this way. Gemma gained 24.1 points [10.3, 41.4] on early false claims but lost 10.3 [1.7, 19.0] on edited truths.

## Layout checks

- [Reversing rows](results/row_order.csv) changed 14 of 58 Gemma verdicts despite the same +31.0 point net effect. Qwen's [direct effect](results/paired.csv) rose to +24.1 points and its [copy edit success](results/controls.csv) fell to 46/58, below 80%. These are the same papers.
- [Moving the target](results/paired.csv) to the first or last column gave −10.3 [−27.6, 6.9] and +44.8 [27.6, 62.1] points for Gemma, −17.2 and +24.1 for Qwen. The earlier win is nearer the first target and farther from the last. The pattern depends on layout, with considerable uncertainty for the first target.
- [Exact matching](results/matched.csv) on target header and value token IDs, positions and total input length retained only 12 Qwen, 15 Gemma and 16 Llama pairs. Effects were +8.3, +20.0 and 0 points respectively. With X/Y/Z headers and a name key, Gemma had 25 matches and a +24.0 point effect. These subsets are descriptive. Hosted offsets are unknown.

## Could fixed position weights explain the pattern?

An [exploratory comparison](results/edges.csv) combines all six permutations of each table. Moving the target from first to last increased the early-minus-late false approval contrast by 55.2 points [27.6, 82.8] on Gemma and 41.4 [10.3, 72.4] on Qwen. In both models, the earlier irrelevant win had less influence when it occupied the middle column. A simple preference for the closer result would predict the opposite change.

Suppose that, within one paper, each of the three labeled columns contributes an arbitrary fixed amount to the YES minus NO log score at each of its possible positions. Let W₁, W₂, W₃ be the contributions of the irrelevant win minus the irrelevant loss at those positions. Then the centered shift W₁ − W₃ must equal the sum of the two edge shifts W₂ − W₃ and W₁ − W₂. This identity is about scores. A thresholded verdict need not obey it.

For false claims the [mean discrepancy](results/edges.csv) was −0.51 nats on Gemma and −0.70 on Qwen. The mean **absolute** discrepancies were 3.30 and 7.54 nats, compared with absolute centered shifts of 4.20 and 9.72. Errors cancel across papers. The additive rule misses substantial variation on individual tables. This post hoc check does not identify the cause. Moving columns changes neighboring tokens, intervening text and the distance to the claim.

## Failures and cost

The [hosted deployment](observations/hosted/summary.json) used Codex with gpt-6.3-astra at medium effort. Its generation policy differs from forced choice. The strict [parser](../../../scripts/centered_hosted.py) retained [452 of 464 replies](results/performance.csv). Of [12 rejected streams](observations/hosted-errors.jsonl), the first lacked event details. The other 11 included an error and a message, with six identified WebSocket errors in the [run record](../log.md#2026-12-25--centered-pilot-before-drawing-fresh-papers). No evidence of tool use. No rejected request was retried.

The three missing late replies allow a [primary difference](results/primary.csv) from −10.3 to 0 points. The separate [planned repeat](results/repeat.csv) had zero approvals, zero changes across 55 comparable prompts and zero disagreements across 29 complete order pairs. The one-sided 95% upper bound on order disagreement is still 9.8%.

[One L40S](observations/gpu/summary.json) completed [3,480 requests](results/performance.csv) in 282.8 worker seconds including preparation. The [completion receipt](observations/gpu/complete.json) survived a client timeout while collecting final logs. [Workspace changes](observations/cloud.json) were $0.28 metered and $0 billed at the check, including any concurrent activity. [Retained hosted calls](results/performance.csv) summed to 1,601.5 seconds across overlapping invocations. The total excludes rejected calls and cannot measure elapsed time.

[Follow-up on the same papers](../isolation/results.md) separates the effects of a reminder, a one-column table and copying values directly from a claim.
