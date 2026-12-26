# Which disagreements tell us whether a second opinion helps?

**Development study · 26 December 2026 UTC.** We used archived votes to compare the accuracy of an adviser alone with the majority of that adviser and two peers. On both tasks the majority gained less with the actual pattern of errors than when we reassigned the same errors to different questions. A proposed correction using only the average accuracy and two override rates predicted a *larger* benefit. The votes themselves expose its failure.

[Plan](plan.md) · [Secondary audit plan](audit-plan.md) · [Vector figure](figures/committee.pdf) · [All runs and votes](votes) · [Results](results) · [Reproduction](../audits.md)

![The change in gain is negative on both tasks. The homogeneous formula incorrectly predicts a positive change. Knowing mean accuracy places the actual gain in an entirely positive range on both historical panels.](figures/committee.png)

## A control that keeps each adviser's accuracy

For each possible adviser, hold the two peers fixed and reassign the adviser's answers uniformly among questions of the same true class. Average over all such reassignments analytically. This preserves true-positive and true-negative rates for that adviser. It changes which mistakes coincide with the peers' mistakes. Repeat with each adviser and all possible peer pairs. The [control](../../../scripts/committee_math.py) needs the correct labels. It cannot be applied to improve predictions on new questions.

| [Task](results/coverage.csv) | Models | Questions / groups | Adviser | Majority | Actual gain, pp | Reassigned gain, pp | [Difference, 95% interval](results/intervals.csv) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BoolQ | 61 | 965 / 935 | 74.79% | 79.20% | +4.41 | +6.99 | −2.58 [−2.75, −2.40] |
| IMDb | 37 | 968 / 968 | 92.43% | 95.28% | +2.86 | +4.08 | −1.22 [−1.46, −1.00] |

Each [gain](results/effects.csv) counts fixes minus losses per 100 decisions. On BoolQ, for example, actual peers fix 9.22 and spoil 4.81. The control fixes 15.38 and spoils 8.39. There are 107,970 and 23,310 assignments of the adviser and unordered peers respectively. These are dependent averages. The intervals use 4,000 paired resamples of passages or reviews, with the portfolio held fixed. Using distinct providers, omitting each provider in turn and restricting to the common three-trial cohort all preserve the directions. Shared training, prompt effects, ambiguous labels and item difficulty could all generate the alignment we see.

**Why the inversion fails.** The [earlier estimator](../override-audit/README.md) assumes the same accuracy q conditional on truth and every pattern of reactions to the two possible hints. With three-way voting, the sum of the actual and reversed override rates equals peer agreement. Reassigning the adviser leaves that sum fixed. Thus an observed decrease in the override rate d mechanically raises the formula's estimate by the decrease divided by 2q−1. On the actual votes it gives +26.44 points for BoolQ and +9.29 for IMDb. Yet the adviser is overruled only 14.02% and 4.78% of the time. Both estimates are impossible. The predicted opposite movements occurred, but a responsible analyst should reject both pooled estimates outright.

**Holding a particular adviser fixed.** The other two judges hurt [20 of 61 advisers on BoolQ and 13 of 37 on IMDb](results/advisers.csv). Simultaneous [sensitivity bands](results/count_sensitivity.csv) allow 5–31 and 0–29 respectively. One observed BoolQ adviser, `openai/text-davinci-002`, passed the aggregate compatibility check even though the formula predicted +4.47 points and the actual change was −4.75. This is a selected example, with no claim of a population error rate. For one BoolQ adviser q was too low to apply the formula.

## What the full votes establish

**Exploratory.** With m equally weighted models and k YES votes on a question, an adviser chosen uniformly and two peers sampled without replacement give

    d = k(m−k) / [m(m−1)]
    Δ = P(majority YES) − P(adviser YES) = d (2k−m) / (m−2)
    G = mean[Δ (2Y−1)],    L = mean |Δ|

Here Y indicates the correct answer. The range [−L,L] is sharp if all labels are unknown. Opposite changes on different assignments of the same question cancel. A fixed deterministic adviser cannot have opposing changes on the same question. Then L equals the mean override rate.

| [Information supplied to the optimizer](audit/identification.csv) | BoolQ gain, pp | IMDb gain, pp |
| --- | ---: | ---: |
| Override rate | [−14.02, +14.02] | [−4.78, +4.78] |
| Complete votes | [−6.32, +6.32] | [−3.29, +3.29] |
| Votes and exact mean accuracy | [+3.75, +6.20] | [+2.47, +3.29] |
| Votes and individual accuracies within 5 points | [+2.52, +6.10] | [+1.56, +3.29] |

We expected at least one unresolved sign with exact mean accuracy. **That prediction failed.** The [solver](../../../scripts/vote_audit.py) varies each item's truth probability in [0,1], using one common truth for all judges. It checks both feasibility and the dual. At a known mean accuracy, assigning agreement with the plurality by increasing or decreasing |Δ| / |2k/m−1| gives the same endpoints. The supplied accuracy values come from the answers. The five-point tolerance is an assumption about what an auditor might know. These are compatible ranges, without a statistical coverage guarantee.

## What to label without knowing any accuracy

One label scores all assignments on its item. Sample item i with probability proportional to |Δᵢ|. Each draw returns +L or −L according to whether the change agrees with the reference. Its expectation is G and variance L²−G². Cauchy–Schwarz minimizes the second moment ∑Δᵢ²/(N²pᵢ) at these weights among single-draw inverse-probability estimates. If L is zero, G is known without labels.

| Design | [BoolQ standard error at 25 draws](audit/designs.csv) | [IMDb](audit/designs.csv) |
| --- | ---: | ---: |
| Uniform items | 1.09 pp | 0.76 pp |
| One override per draw | 2.66 pp | 0.77 pp |
| Sample by overrides and score all decisions | 1.20 pp | 0.42 pp |
| Sample by absolute net change | 0.91 pp | 0.33 pp |

These are exact sampling errors for independent draws **with replacement** from a fixed panel. The last design lowers variance relative to the third by 42.9% and 38.5%. The [illustrative samples](audit/audit_checks.csv) gave 23 and 22 favorable draws. They use already evaluated archives. See the [next study](../reward/README.md) for a sample saved before measuring the full effect and the distinction between a random portfolio and a fixed team.

## Provenance

[HELM Classic 0.3.0](https://crfm.stanford.edu/helm/classic/v0.3.0/) by Liang and colleagues, [BoolQ](https://aclanthology.org/N19-1300/) by Clark and colleagues ([CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)), and [IMDb](https://ai.stanford.edu/~amaas/data/sentiment/) by Maas and colleagues. We derived response codes, group hashes and aggregate tables. Underlying rights and source terms remain with their owners. [Pinned objects](sources.csv) and [checksums](votes/downloads.csv) support reconstruction. No review text or generated prose is redistributed.

Filtering on successful parsing restricts the target. Two IMDb panels shared 989 IDs but zero matching reviews at the same ID. We used the largest exact input panel. A [second parser](../../../scripts/committee_raw_check.py) confirmed 243,971 literal grades across trials. The plan was committed at `ca3b31e` before retrieval. The staged analysis code was committed unchanged after execution because a shell command failed. The [log](../log.md#2026-12-26--natural-task-feasibility) describes that timing and the later checks. All analyses here were conducted by Codex without independent human validation.
