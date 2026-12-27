# Post-score numerical check

**27 December 2026, 04:58 UTC.** The registered procedure has finished, and
its decision stands. The strict screen failed on the comparison with the
last-prompt state. The following check was specified after seeing that
outcome, before its two additional fits.

The worker saved the two raw answer logits and the full vocabulary
log-sum-exp in FP32. Computing the log-sum-exp of the two stored logits
in FP64 on the host and subtracting the rounded full normalizer yields
an estimated mass just above one on 4,485 of 5,083 unique prefixes. The
largest absolute discrepancy from one was below 1.83 parts per million.
Even a tiny difference could matter because the analysis standardizes
scalar columns before fitting.

1. Count affected unique prefixes, logical slots including repeats, and
   sources. Report the number exceeding one by more than one part per
   million. Check individually selected probabilities, the saved maximum
   and the binary probability separately.
2. Clamp only the two-token mass to [0, 1] **before** taking its mean,
   minimum, maximum and standard deviation over each source's three slots.
3. Remove all four mass summaries entirely. Clamping alone could preserve
   numerical variation just below one.

Preserve the exact private validation split, training errors, scaling rules,
penalty, features outside this block and resampling streams. Use the already
verified activation archive. No new inference, new labels, alternate
endpoint or decision. Report both additional results, including the
paired final-versus-prompt and final-versus-baseline estimates on held-out
unanimous triples. These checks address numerical sensitivity. Neither
is an independent replication or a substitute for the frozen comparison.

## Findings

The [sensitivity output](results/numerical.json) includes both refits. The
estimated mass ranged from 0.9999982315 to 1.0000018250 across distinct
prefixes. Its standard deviation was 0.0000004112.

| Overshoot | Unique prefixes of 5,083 | Draft slots of 7,920 | Sources affected of 2,640 |
|---|---:|---:|---:|
| Any amount | 4,485 | 6,998 | 2,451 |
| More than 1 part per million | 208 | 305 | 186 |
| More than 2 parts per million | 0 | 0 | 0 |

No selected-token probability, two-choice probability of the emitted answer
or maximum token probability lay outside [0, 1]. Repeated slots share the
same measured prefix and thus can share a rounding error.

| Model input | Brier improvement over text and confidence | Brier improvement over prompt state |
|---|---:|---:|
| Frozen mass | +0.002046 [+0.000460, +0.003710] | +0.001771 [−0.000078, +0.003660] |
| Clamp before slot summaries | +0.002087 [+0.000521, +0.003714] | +0.001636 [−0.000224, +0.003512] |
| Omit mass summaries | +0.002022 [+0.000436, +0.003674] | +0.001581 [−0.000270, +0.003458] |

Each row adds the final pre-verdict state and measures the reduction in
Brier loss on the same 974 held-out unanimous triples. Each comparator uses
that row's confidence features. The intervals use 10,000 paired source
resamples and equal weight for the two corpora. The largest absolute change
in the principal point estimate was 0.000041. Both additional comparisons
with prompt states remained inconclusive. Each passed the 315 direct point
checks. No change to the frozen score or scientific decision.

The additional [script](numerical.py) and two fresh fits took 10.74 seconds
on a single local CPU thread with 1,604,091,904 bytes peak resident memory.
A future measurement could store probabilities normalized in higher
precision or store the mass of the excluded tokens directly. These outputs
do not permit reconstruction of the full vocabulary distribution.
