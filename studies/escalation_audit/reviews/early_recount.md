# EA1 · Independent recount of handoff completion

**28 December 2026 UTC.** All 130,520 query paths and signs agreed. The [independent check](early_recount.py) matched 592 numerical fields on constructed rows and 2,880 on the six public ProEval tasks. The deterministic rule reproduces a fair half-sample score **per input**. Sharing one panel assignment across questions can change the joint distribution.

## What was checked

I used [the plan](../supplement_plan.md) and [the proposed rule](extension_prior.md), inspected [the implementation](../completion.py), and reused the public decoder and grouping keys. I independently computed releases, contrasts, calls and grouped moments. At each handoff I tabulated all completions of the unseen votes with truth, invalidity and up to six different wrong answers. In increasing role order I requested a vote exactly when two remaining completions differing only there could change the score. This tests the specified order. It does not optimize the order. Every automatic case returned zero without another query.

The 3,263 canonical states cover all equality patterns up to renaming wrong answers. Each was checked on the four arms of every complementary partition and on both live endpoints with either one or two shared roles. The undoubled scores have multiset $\{0,0,D,D\}$ or $\{0,D\}$ respectively. Sharing roles changes the endpoint and hence $D$.

For full completion, I used the sum of assignment probabilities of all referring panels as $q$ and tested $HD/q$ at all five mixed fractions. The 180 public profiles include 50 diagnostic two-voter link configurations. A link can need **four** deferred votes and falls outside the three-deferred-vote comparison. The other 130 profiles cover the fixed and randomized partitions, one shared role and full completion on all mixed triples or the fixed pair. I also checked all 2,080 numerical fields for those 130 rows against the [saved table](../results/extension/completion.csv). Comparisons use absolute or relative tolerance $10^{-12}$. The four-column test used constructed votes only. No private data, model calls or new labels.

## Clustering can break equality with a random half sample

Give two inputs truth 0 and votes `011111` and `111011` in role order. Their contrasts are +1 and −1. Sampling the whole group with a fair coin always yields a sum of zero. With partition 015 versus 234, the old and 015 arms retain only the first sign. The new and 234 arms retain only the second. Doubling yields group sum +2 or −2. Add a separate all-correct singleton and the assignment SD of the three-input mean is **2/3 versus zero**. The one-shared-role version also has SD 2/3 on these rows.

For each group I computed the second moment of its score total over arms and subtracted its squared target total. Summing across groups and dividing by the squared input count gives the assignment variance. Enumeration of every joint assignment on the two groups agreed. On composition GQA, three image groups have multiple nonzero contrasts, one with opposing signs. Assignment SDs per 1,000 are **7.583** for a fair coin per group, **7.517** for fixed 015 and **7.539** for randomized partitions. None of the other nine task–roster combinations had a group with multiple nonzero full-turnover contrasts. These independent group lotteries differ from the earlier fixed quotas.

## Operational cost

These are expected changes per 1,000 turnover inputs compared with randomly serving the two original endpoints equally. The four-arm policy chooses the partition uniformly. Full Horvitz–Thompson completion uses the same live distribution. The common-role column gives just the additional calls for its separate endpoint comparison.

| Task | Deferred calls, early | Deferred calls, full | Deferred calls, common role | Early six-call inputs | Change in reviews | Change in wrong releases | Change in early service loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 23.08 | 88.89 | 14.78 | 1.71 | −0.695 | +0.295 | +29.02 |
| SVAMP | 26.75 | 99.64 | 20.71 | 2.18 | +0.357 | +0.079 | +8.56 |
| GQA | 551.28 | 1,725.46 | 380.50 | 24.68 | −2.597 | +3.514 | +354.30 |

Resource price counts every review and 0.01 per response. The last column adds the [illustrative harm](../plan.md) of 100 per wrong release. On GQA the additional resource cost was 2.9156 units. Excess wrong releases contributed another 351.3889. Partition choice matters even at equal exposure. On composition Jigsaw the fixed partition added 14.833 wrong releases per 1,000 while randomizing over partitions reduced them by 10.759. These are retrospective contrasts on the same proxy labels.

Early stopping needs a trusted label before deciding which hidden roles to query. The archive cannot establish that later voters remain isolated, can be called sequentially with unchanged responses, or can be retained and queried after adjudication. The price omits those delays, retries and any separate independent adjudication. The full scorer relies on its caller to pass only completed handoffs.

Run from the root with the six previously verified local public files and saved supplement table.

```bash
artifacts/reviewer/expansion/venv/bin/python -B -m studies.escalation_audit.reviews.early_recount
```
