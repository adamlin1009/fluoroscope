# What changes if the reference is wrong?

**Post-result sensitivity on the same public predictions.** Neither the upstream flags nor the perturbations are independent adjudication. The locked parser and original outputs remain unchanged.

## Reconcile the archived error flags

I compared the stored per-model error bits with the loss from the frozen canonical answer and key. A panel that issues an answer may have inconsistent underlying bits, so I report both extremes. The [source evaluator](https://github.com/google-deepmind/proeval/blob/2b8fbcfb1a8262c1acccb10fa1f2d4707a2d2296/proeval/evaluator/predictor.py) uses lowercased strings for GQA, a floating-point tolerance for math and a strict toxicity threshold. EA1 uses compact case-folded strings, decimal equality and a weak threshold in its primary proxy analysis.

| Primary roster | Discrepant valid votes / valid votes | Old wrong by flags | New wrong by flags | Locked wrong counts |
|---|---:|---:|---:|---:|
| GSM8K | 12 / 7,907 | 22 | 24 | 20 → 22 |
| SVAMP | 0 / 4,194 | 14 | 12 | 14 → 12 |
| GQA | 4 / 11,994 | 131–132 | 163–166 | 131 → 164 |
| Jigsaw proxy | 174 / 9,000 | 316 | 172 | 295 → 163 |

[All rows](results/sensitivity/scores.csv). On GQA the flags allow a conservative difference from +31 to +35 errors. Its sign is insensitive to those few mismatches. They include conflicts among nominally equivalent answers. The published comparison code by itself does not establish why the historical fields disagree. A single token cannot both incur a loss and avoid it on the same case. Keep a common loss definition when using a cancellation identity. On Jigsaw the registered strict-threshold sensitivity removes every mismatch. Six invalid StrategyQA responses have upstream correct flags. Invalidity still triggers the original handoff rule.

## How many arbitrary corrections could remove the direction?

These are the fewest affected **source groups** needed to reach or cross zero in the full recorded sum, or make its guaranteed sign disappear when unreviewed conflicts are unknown. Within an affected group each item can have a different corrected reference.

| Turnover | Full replacement | Replacement, conflicts unknown | 50% mixed audit excess |
|---|---:|---:|---:|
| GSM8K | 2 | 2 | 3 |
| SVAMP | 1 | 1 | 1 |
| GQA | 29 | 27 | 33 |

[Exact budgets](results/sensitivity/robust.csv) · [Recount](sensitivity.py). Both-panel action logs are available in the second column of replacement results. Either handoff earns a key. On GQA 17 arbitrarily corrupted image groups, just under 1%, leave a lower endpoint of +5 wrong releases per 1,000 inputs including all eight conflicts, and +1.36 excess wrong releases for the mixed design relative to a fair endpoint lottery. If the intervention can only **add** acceptable aliases while preserving the original reference, the GQA group counts to remove the three directions become 32, 28 and 62. These are adversarial budgets conditional on archived predictions. Source sampling, changed answers, incomplete image context or systematic task ambiguity could dominate them.

For each case accumulate a signed weight $a_z$ for every automatic token $z$. For the replacement use +1 for a new release and −1 for an old one. For the audit excess in units of 1/36 use +1 for each of the 18 mixed triples and −9 for each endpoint. A reference $y$ gives score $\sum a_z-a_y$. Attain both extrema by making the token with largest or smallest weight correct, including an unissued token if available. With two possible answers enumerate both. With three or more names an unissued token always exists because each distinct release needs at least three of the six votes. For additional acceptable answers remove favorable or unfavorable error terms together. In each direction, add up the possible changes per group and sum the largest group changes first. This is sharp since the changes are uncoupled between groups. If only either-panel handoffs are labeled, set the known score of automatic conflicts to zero and deduct one unit of margin per conflict. Keep one reference per case across every design.
