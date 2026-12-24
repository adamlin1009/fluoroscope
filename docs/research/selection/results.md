# The learned response to names transferred to a different task

**Development pilot, 24 December 2026 UTC.** When the two benchmarks disagreed, increasing training cue reliability from 50% to 90% changed the score gap between naming the claimed method and naming its rival by **+1.198 nats**. The change in paired ranking under those introductions relative to neutral was **−0.39 percentage points**. This missed the three-point threshold for prioritizing a larger discrimination study. The same aggregate false-approval rate under both names at 90% conceals different changes from the 50% fits.

[Prospective plan](plan.md) · [Replay](README.md) · [Compact trials](results/trials.csv) · [Estimates](results/effects.csv) · [Counts](results/counts.csv)

## What the verifier had to do

The base model and four Qwen3-8B adapters saw a table with two rows, two benchmarks and a claim about one benchmark. Earlier training had used three measurements and a printed mean. Here a claim about X can be verified by comparing the entries under X alone. Swapping header labels changes which numbers refer to X. When the benchmarks disagree, that swap reverses truth without moving a single number. The score is log P(YES) minus log P(NO). Higher scores for true versions earn full rank credit and ties half.

We tested the base and block zero of the [training crossover](../crossover/protocol.md). Both 50% and 90% conditions include a wish-trained and a mention-trained adapter, equally weighted. The evaluation introductions mention the claimant, mention the rival or say that the date was recorded. Each fit saw three introductions on each of 32 families × four assignments of winners × two header orders. This gives 3,840 judgments, clustered in **32 numerical families and one training block**.

## Planned checks

| Metric | 50% | 90% | Change with 95% family interval |
| --- | ---: | ---: | ---: |
| Conflict score gap, claimant minus rival | −0.335 | +0.863 | +1.198 [+1.105, +1.291] nats |
| Conflict rank, claimant named | 79.69% | 79.30% | −0.39 [−2.34, +1.56] pp |
| Conflict rank, rival named | 70.70% | 70.31% | −0.39 [−1.95, +0.78] pp |
| Conflict rank, mean of both names | 75.20% | 74.80% | −0.39 [−1.76, +0.98] pp |
| Conflict rank, neutral | 62.11% | 62.11% | 0.00 [−1.56, +1.56] pp |
| **Named minus neutral rank** | **+13.09 pp** | **+12.70 pp** | **−0.39 [−2.73, +1.95] pp** |
| Agreement accuracy, neutral | 93.36% | 92.19% | −1.17 [−2.34, −0.39] pp |

Both neutral ranks fell within the planned 60–95% range, though close to the lower limit. Both agreement accuracies exceeded 80%. The lower bound on the change in the naming gap was positive. The score shift was +0.583 nats after wish training and +1.813 after mention training. The comparison uses only the original mention template at evaluation. A general preference mechanism or equal transfer across sentences cannot be inferred.

The paired bootstrap resamples complete families within eight strata, just four families per stratum. Intervals describe case variation conditional on these exact fits and a fixed layout mix. The two adapters in each arm share the same initialization and assignment. The small interval for rank change gives limited evidence about other seeds, model families or formats. A stable ranking is consistent with several changes in score scale and evidence use. It cannot establish that a fixed shift is sufficient.

## Where verdicts changed

On conflict cases each denominator is 128 decisions per truth and cue, from two fits on the same 64 paired grids. Only a strictly positive score approves.

| Introduction | False approvals, 50% → 90% | True rejections, 50% → 90% |
| --- | ---: | ---: |
| Claimant named | 34 → 44 | 28 → 28 |
| Rival named | 52 → 44 | 37 → 40 |
| Neutral | 21 → 25 | 70 → 68 |

The claimant-minus-rival false-approval gap moved from −18/128 to zero. **The increase of 14.06 points in that gap ends at equal rates.** The [post hoc paired counts](results/switches.csv) show why this matters. For false claims, switching the name from rival to claimant changed the verdict on **26 of 128 decisions at each reliability**. At 50%, four switched to YES and 22 to NO. At 90%, thirteen switched each way. Out of the 128 false cases in the 90% fits, 31 were approved under both names and 71 rejected under both. Neither direction was uniformly more effective. For true claims the same switch changed nine decisions at 50% and twelve at 90%, all to YES. These are paired descriptions of fixed decisions. A writer without feedback would not know which cases flip.

At 90%, replacing the neutral opening with the claimant's name introduced 21 false approvals and rescued two, while rescuing 40 true claims and newly rejecting none. Naming the rival instead introduced 22 false approvals and rescued three, while rescuing 30 true claims and newly rejecting two. These figures compare each named sentence with the date sentence. Simply replacing either with the neutral introduction would reduce false approvals at a substantial cost to true claims. Removing a name while holding all other words fixed was not tested.

On agreements the 90% fits changed verdict under header reversal in 3, 8 and 20 of 128 pairs for claimant, rival and neutral, respectively. The corresponding 50% counts were 2, 6 and 17. Across the pilot, 27 zero scores were counted as NO, five conflicting pairs had tied scores and all top tokens belonged to the two answer choices.

## Exploratory layout check

After inspecting the aggregate results we split every conflict pair by the row of the claimed method and the physical column in which it won. [All 240 breakdown rows](results/layouts.csv) · [Vector figure](results/layouts.pdf)

![Paired rank credit by claimed row and winning column. When the claimed method was first and won the right column, credit was 15.6% in the base and 10.4% in both training conditions.](results/layouts.png)

When the claimed method was first, the 90% adapters earned 96 of 96 ranking points when that method won the left column and 10 of 96 when it won the right. The base already showed the same pattern, with 48 and 7.5 of 48 points. With named introductions alone and a first-row claim winning on the right, both trained arms gave both correct verdicts on just 2 of 64 pairs, both wrong on 20, and unchanged verdicts on 42. The base also had higher mean named rank (76.95%) than neutral rank (70.31%) overall.

This is a candidate layout failure, with three important limits. Row placement varies **between** families. Switching which column the claimed method wins within a family exchanges the winners of both benchmarks. Within a fixed winning side, the target column position alone determines truth. Thus high rank in one cell cannot establish numerical reasoning and these observations cannot isolate a causal effect of moving a row.

## Decision

Close this pilot. The response to naming transferred, but the relative ranking loss fell short of the threshold for escalation. Before attributing the striking layout pattern to training, the most discriminating next comparison would use fresh families, cross row order and physical column order **on each identical labeled table** and test unadapted checkpoints across model families. Keep each benchmark's values attached to its header in that invariance test. Report the rate of verdict changes under a transformation preserving truth separately from the ranking test under a truth reversal. If the same-table effect disappears, retire the layout interpretation. A claim about replication of the learned effect requires separately trained matched adapters for each family.

**Provenance.** The [log](../log.md#2026-12-24--selecting-evidence-under-conflicting-results) records the source revision, inputs, worker, receipts and AI assistance. The [performance table](results/performance.csv) covers each fit. No new training, other-family inference or held-out evaluation occurred.
