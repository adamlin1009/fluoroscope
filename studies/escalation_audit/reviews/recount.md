# Independent recount of the two EA1 development pilots

28 December 2026 UTC · [Study plan](../plan.md) · [Scalar implementation](recount.py)

**All 124 supplied fields agree.** The new panel automatically released fewer wrong answers on each fixed bank. The comparison using only escalations was inconclusive in 9,152 of 10,000 StrategyQA allocations and 8,931 of 10,000 MMLU allocations. The intermediate panel released more wrong answers per arrival than either endpoint on both tasks.

I used the investigator's note, data notice and two reduced ProEval CSVs. I computed both replays before opening the reference JSON files. I did not inspect or import either supplied Python script. The note already disclosed the headline answers. These are retrospective checks of the same rows, with no fresh evaluation or verification against upstream source text. Distinct indices establish row counts only. They cannot establish independence or rule out shared sources.

## Checks and access

Run from the repository root with the private pilot package in its original local directory.

```sh
artifacts/reviewer/bridge_audit/venv/bin/python -B studies/escalation_audit/reviews/recount.py
```

`audit(directory)` accepts a directory containing both reduced CSVs and both reference JSONs. The default is `artifacts/reviewer/bridge_audit/Bridge_Audit`. It returns aggregates in probability units and raises on disagreement. Both Python 3.12 environments, NumPy 2.3.5 and 2.5.5, produced identical results. NumPy provides the seeded permutations. All other calculations use the standard library.

- Each CSV passed the role order, unique index, key, vocabulary and length checks. The independently encoded signed-byte digests matched. Invalid vote counts in old then new role order were (0, 0, 13, 0, 7, 0) and (0, 0, 0, 0, 6, 0). Every row stayed in the denominator.
- `feedback` receives only the arm, its votes and a reference on escalation. It rejects an unsealed automatic label or a missing escalation label. Precomputation stores the handoff indicator and signed contribution per potential assignment. Each estimate uses only the selected entries. The scorer alone compares it with the full-label target. This offline separation affords no physical blinding.
- Across 1,458 binary and 62,500 four-class combinations including invalid votes, direct scoring matched the sum of the three contributions. Every automatic contribution remained zero under every possible reference. On seven evenly spaced rows per task, all 210 allocations of sizes (3, 2, 2) gave the predicted mean and randomization variance in aggregate.
- Each reference contained 62 scalar values, including names, sizes, digest, both exact and replayed SDs, percentiles and planning numbers. Field sets, scalar types, counts and strings match exactly. Floating values match within an absolute tolerance of 10⁻¹¹ in reference units. My initial interval used the exact normal quantile. The supplied first intervals use 1.96, moving endpoints by at most 0.0013 per 1,000. I used 1.96 for the replay after checking that convention. Neither task's coverage or decision counts changed.

## What the independent scorer saw

Wrong releases are counted per 1,000 arrivals. Conditional error divides by automatic releases only. The bridge risks below require the full scoring key.

| Task and panel | Reviews | Automatic | Coverage | Wrong | Wrong per 1,000 | Conditional error |
|---|---:|---:|---:|---:|---:|---:|
| StrategyQA old | 503 | 1,100 | 68.62% | 195 | 121.65 | 17.73% |
| StrategyQA new | 279 | 1,324 | 82.60% | 170 | 106.05 | 12.84% |
| StrategyQA bridge | 250 | 1,353 | 84.40% | 216 | 134.75 | 15.96% |
| MMLU old | 974 | 560 | 36.51% | 166 | 108.21 | 29.64% |
| MMLU new | 759 | 775 | 50.52% | 125 | 81.49 | 16.13% |
| MMLU bridge | 521 | 1,013 | 66.04% | 209 | 136.25 | 20.63% |

The bridge's conditional error was lower than old's on both banks, yet it released enough additional answers to increase harm per arrival. At the pilot shares, replacing old with bridge on just the bridge assignments adds an expected **4.36 and 9.34 wrong releases per 1,000 total arrivals** respectively. All other assignments stay fixed in this comparison.

## Random allocation

Triples follow old, new, bridge order. Use the sum of the signed arm means, including automatic zeros. The first two terms count a representative's caught errors with opposite signs. The third counts the new representative's errors minus the old representative's on bridge reviews. Differences, intervals, percentiles and SDs below use units of wrong releases per 1,000 arriving items.

| Quantity | StrategyQA | MMLU |
|---|---:|---:|
| Seed | 731310 | 731311 |
| Rows and vote calls | 1,603 and 4,275 | 1,534 and 4,091 |
| Arm sizes | 535, 534, 534 | 512, 511, 511 |
| Full-bank signed totals | 189, −128, −86 | 457, −288, −210 |
| Full-bank new minus old | −15.596 | −26.728 |
| First reviews | 179, 90, 81 | 331, 245, 171 |
| First signed sums | 65, −49, −39 | 161, −90, −52 |
| First estimate | −43.299 | +36.567 |
| First unpooled 95% interval | [−92.526, +5.929] | [−31.770, +104.903] |
| Mean estimate | −15.797 | −26.662 |
| SD across allocations | 23.489 | 33.251 |
| Exact allocation SD | 23.673 | 33.697 |
| 2.5th and 97.5th allocation percentiles | [−61.973, +31.548] | [−92.535, +38.505] |
| Correct sign, ignoring uncertainty | 76.48% | 79.16% |
| Interval covers the fixed target | 96.20% | 95.89% |
| Correct decisive | 8.16% | 10.49% |
| Wrong decisive | 0.32% | 0.20% |
| Inconclusive | 91.52% | 89.31% |
| Expected reviews by arm | 167.88, 92.94, 83.28 | 325.09, 252.84, 173.55 |
| Expected total reviews | 344.099 | 751.478 |
| Mean observed reviews | 344.145 | 751.495 |

The MMLU first estimate points the wrong way. Both first intervals include zero. The 10,000 permutations per task measure variation conditional on the fixed rows. They supply no additional independent sources.

For signed potential scores $x_a$, arm sizes $m_a$ and $N=\sum_a m_a$, write $S^2$ for the across-row sample variance with denominator $N-1$. Random partitioning without replacement yields

$$
\operatorname{Var}(\widehat\Delta)
= \sum_{a<b} \frac{m_a m_b}{N}
  S^2\!\left(\frac{x_a}{m_a}-\frac{x_b}{m_b}\right)
= \sum_a \frac{S^2(x_a)}{m_a} - \frac{S^2(\sum_a x_a)}{N}.
$$

The code uses the pairwise form with rational arithmetic through the variance calculation. The replay interval uses 1.96 times the square root of the sum of observed within-arm sample variances divided by their respective arm sizes. It omits the negative finite-bank term, which helps explain the slightly high coverage here.

## Paired subsets and planning

For a simple random subset of $m$ rows, the paired variance is $(1/m-1/N)S^2(d)$, where $d$ is each row's new minus old wrong-release indicator. Identical actions contribute zero, including two escalations. Each differing action needs one label for the offline comparison. If every handoff requires resolution, the two-escalation rows each add one shared label.

| Quantity | StrategyQA | MMLU |
|---|---:|---:|
| Paired subset and vote calls | 712 and 4,272 | 681 and 4,086 |
| Exact paired SD per 1,000 | 8.567 | 9.789 |
| Changed actions on full bank | 490 | 594 |
| Both release differing answers on full bank | 28 | 13 |
| Both escalate on full bank | 160 | 576 |
| Expected labels on changed actions | 217.64 | 263.70 |
| Of those, conflicting automatic answers | 12.44 | 5.77 |
| Expected labels for all handoffs and conflicts | 288.71 | 519.41 |
| Fresh-item variance coefficient | 0.99228740 | 1.85916742 |
| Planned total at 5 per 1,000 | 311,535 | 583,698 |
| Planned total at 10 per 1,000 | 77,886 | 145,926 |
| Planned total at 20 per 1,000 | 19,473 | 36,483 |
| Planned total at 30 per 1,000 | 8,655 | 16,215 |

The paired advantage assumes six votes on selected rows and access to labels on automatic conflicts. The matched budget counts votes only. The illustrative fresh-item coefficient is $3\sum_a S^2(x_a)$. Multiply by $(z_{.975}+z_{.8})^2$, divide by the squared shift in probability units and round up to a multiple of three. This assumes independent sources and uses exact normal quantiles for planning. The arithmetic gives no guarantee under source clustering, role drift, label errors or a different case mix.
