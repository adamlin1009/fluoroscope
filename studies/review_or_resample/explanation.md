# Where a review advantage can come from

27 December 2026 UTC, before acquisition. This secondary check uses the original [decision rules](estimands.md) and [sealed-join scorer](analysis.py). The primary comparison and decision thresholds stay fixed. No extra calls, fitted scores, recovery responses or alternate readers enter these calculations.

## Separate the panel from the drafts

Let $R$ denote distributed review, $B$ the same three readers answering unaided and $S$ six writer samples. Use the same start and the same split trigger for all three. An invalid start defers and a unanimous start keeps its verdict. Only valid splits contribute to the differences. Average all 20 starts and all six reviewer assignments on each source, retaining failed assignments and half correct mass on a valid six-vote tie. Keep all original inputs in the denominator.

$$
R-S=(R-B)+(B-S).
$$

Each symbol here stands for correct decisions per input. The first term measures the incremental result of showing drafts in the recorded review protocol. The second measures switching to an unaided panel instead of resampling. A positive total with an unresolved first term leaves the value of showing drafts uncertain. Model identity, sampling and aggregation also differ between the second pair.

For each ordered comparison define $C_L,C_R$ as correct masses on the left and right and $I_L,I_R$ as indicators of issued decisions on the same assignment. Split the signed difference into three contributions.

| Output | Contribution on a split |
|---|---|
| `both_issued` | $C_L I_R-C_R I_L$ |
| `left_only` | $C_L(1-I_R)$ |
| `right_only` | $-C_R(1-I_L)$ |
| `net` | Sum of the three contributions |

These are percentage points per original input. A case on which neither policy answers contributes zero. A one-sided answer contributes only if correct. The three issuance categories are specific to each pair. Only the **net** values must add across the two steps. In particular, when the unaided panel defers, review and sampling may still both answer.

## Track changes from the initial majority

Separately compare review and sampling with keeping the starting majority. The signed net is errors corrected (`rescued`) minus correct starts turned wrong (`spoiled`) minus correct starts lost to deferral (`correct_deferred`). Turning a wrong start into a deferral (`wrong_deferred`) also matters to an operator, though both outcomes score zero. The difference between the two net gains must reproduce the primary comparison on each source.

## Do readers repeat the assigned verdict?

On each valid split, compare a reader's assisted and unaided decisions against the verdict of the **particular draft assigned to that reader**. Stratify by whether this draft agreed with the reference (`draft_correct`) or disagreed (`draft_wrong`). A minority draft can be correct. For each reader, `paired_coverage` is the percentage of assignments in the stratum where that reader gave both responses. Other readers may be missing. On these matched responses report the percentages agreeing with the assigned verdict, `assisted` and `unaided`, and their paired difference in points.

The unaided answer is reused on that question. A positive difference on wrong drafts means more agreement with an incorrect verdict. This descriptive pattern can reflect the reason supplied, the additional prompt, selection into paired responses or reliance on the recommendation. It cannot identify copying or any cognitive mechanism.

## Computation and verification

The [implementation](explanation.py) returns `by_task[corpus][writer]` and, when all five published tasks are present, `five_task[writer]`. Writer keys include `equal_writers`. Tasks and writers receive equal initial weights. For conditional rates, average the numerator and denominator masses before division. The `pooled` reader row starts with equal reader weights before conditioning as well. Recompute every ratio in each of 10,000 paired within-task source resamples, seed 730109, retaining both writers and reusing the original bootstrap stream. Stints contributes no outcomes. Each leaf gives the point followed by the 2.5th and 97.5th percentiles. The intervals are pointwise. Any undefined replicate suppresses that interval and is counted in `undefined_replicates`.

Run locally after the gated join with the same rows as both original reports.

```python
from studies.review_or_resample import explanation

report = explanation.analyze(rows)
checks = explanation.verify(report, original, gold=gold, transfer=transfer)
```

Here `original` is the expansion report, `gold` the [fixed-reference sensitivity report](gold_sensitivity.py) and `transfer` the [value-versus-risk report](../review_value/evaluation/__init__.py). The check compares shared point estimates and available matching intervals with the expansion report. It compares both primary points with the separate reference-sensitivity calculation. It returns the comparison count and maximum absolute difference in points, rejecting discrepancies above $10^{-9}$ points. The decomposition shares validation, vote scoring and bootstrap functions with the expansion analysis. The [independent recount](recount.py) remains a separate check.

The [tests](tests/test_explanation.py) use fabricated rows, including exact copying, ties, missing votes, correlated writer pairs, sparse denominators and individually enumerated reader assignments. A separate rehearsal on 10,000 invented sources with 10,000 resamples reproduced 27 point and interval values from the [supplied reference](reference/six_draw.py) within $6\times10^{-13}$ points.
