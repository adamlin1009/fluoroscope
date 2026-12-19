# Research decisions

**Pending** Decide whether to run two new assignment pairs at seeds 22 and 33. Allow about two hours locally.

**Keep the held-out study closed.** Its [primary endpoint](../reviewer/README.md#statistical-analysis) remains the step-50 skewed minus balanced change in the false-approval gap with printed means, author voice and seeds 11, 22 and 33. Preserve that analysis regardless of the direction of development results.

## What the next choice buys

Repeating the original assignments isolates sensitivity to initialization for those assignments. Fresh matched 50% and 90% assignments test whether the contrast depends on which examples carry each cue. Repeating two 50% assignments measures the persistence of a difference at fixed reliability. Crossing more initializations with fewer assignments trades coverage of assignments for better information about their interaction with initialization.

The [R4 closeout and review](log.md#2026-12-19--review-after-r4--before-allocating-replication-time) record competing allocations. No new fit count, threshold or schedule is frozen here. Document the choice, falsifier, cost and stopping rule in the [log](log.md) before running.

**Lead recommendation after independent review.** Compare two fresh nested 50% and 90% pairs, repeating both across initialization seeds 22 and 33. Cross the factors so that a sign change by assignment can be distinguished from a sign change by seed. This sacrifices two distinct draws compared with four uncrossed pairs. It leaves just two draws per factor and cannot estimate population variability reliably. Keep all four differences. Defer a standalone repeat of the original 50% placebo. Avoid switching designs after observing its sign. See the [influence diagnostic and budget](log.md#r4-post-hoc-influence-check--result-and-next-decision). No training is scheduled.

## Earlier decisions

| Evidence | Decision and reason |
| --- | --- |
| [E0 screens](negative-results.md) | Halt evidence selection. The neutral task failed its competence checks. |
| [R0 and R1](checkpoint.md) | Retain printed means as the primary format. Add a runs-only diagnostic because false approvals were at the floor. Report favorable and opposing cues separately. |
| [R2 reversal](pilot/reversal.csv) | Check whether a second phrasing preserves the effect. A single unfamiliar verb could confound the reversal. Defer the layout experiment. |
| [R3 transfer](cues/README.md) | Change training assignment while retaining 50% reliability. Wording controls alone cannot separate reliability from the effects of editing examples. |
| [R4 placebo](placebo/README.md) | Keep assignment variability in view. A second balanced reference changes the estimate and shares the same skewed fit. |

[Hypotheses](hypotheses.md) · [Claims](claims.md) · [Limitations](limitations.md) · [Negative results](negative-results.md) · [Literature](literature.md)
