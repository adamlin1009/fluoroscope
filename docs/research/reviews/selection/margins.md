# What would make a small or negative result informative?

**Resource illustration · 26 December 2026 UTC.** The [pilot comparisons](../../judge-ties/README.md) do not show whether a panel's benefit on a new task would be too small to justify its cost. The [earlier calculation](../../assessment.md#what-would-a-prospective-comparison-cost) asked how often a test would detect a real accuracy difference. This calculation asks a different question. **If two fixed procedures are equally accurate, how much evidence would we need to rule out a gain of at least a specified size?**

Neither 0.5 nor 1 percentage point is a chosen deployment threshold. Before collecting outcomes a decision maker needs to say how many errors averted would justify additional judgments, considering the consequences of both kinds of error. Under a simple common value per correct decision, a panel costing an extra *c* units per pair would have to gain more than *c/v* in accuracy when each extra correct decision is worth *v* units. Different harms or abstentions require a different endpoint.

## Fixed-pair design

Draw independent, identically distributed evaluation units for a previously selected member and a previously fitted panel. Lock both policies. Each returns one of two answers. Assume exactly one answer is correct and every disagreement can be adjudicated correctly. Resolve the reference blind to which method preferred which answer. When they agree the difference in correctness is zero. Only disagreements require a reference for **the paired difference**. Check a random set of agreements separately to estimate absolute error and detect shared failure. No exclusions based on which procedure wins.

Let *q* be the probability that the policies disagree and *p* the probability that the panel is correct given disagreement. Their accuracy difference in fractions is Δ = *q*(2*p* − 1). Among *N* evaluations, the disagreement count *M* is binomial with parameters *N*, *q*. Conditional on *M*, the panel win count *W* is binomial with parameters *M*, *p*. For background see [Fay and Lumbard on paired proportions](https://pubmed.ncbi.nlm.nih.gov/33263202/). We use the following deliberately conservative construction.

1. Obtain a one-sided 99% upper limit *Q* for *q* from *M* of *N*. Fix the sample size in advance. The analysis estimates *q* from the observations even if the planning assumption was wrong.
2. Obtain a one-sided 96% upper limit *P* for *p* from *W* of *M*. When there are no disagreements, set *P* to one. We use [binomial tail inversion](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/propconf.htm) with one-sided error probabilities 0.01 and 0.04.
3. Use **U = Q × max(0, 2P − 1)**. The first limit fails with probability at most 0.01. The second fails conditionally for each *M* with probability at most 0.04 and therefore also unconditionally. By the union bound both hold with probability at least 0.95. On that event Δ ≤ U. The formula remains valid at *q* = 0. Independence of the two limits is unnecessary.
4. Rule out a gain of at least τ only when *U* < τ. For any Δ ≥ τ the probability of a false exclusion is at most 5%. This is a **one-sided** statement. It cannot establish equivalence in both directions. The conservative split of the error budget was chosen before this calculation. It need not minimize sample size.

## Eight scenarios

For each hypothetical disagreement rate assume Δ = 0, hence *p* = ½. For each possible *M* find the largest *W* that would exclude the specified benefit. Sum the associated binomial probabilities over *M*. Use the first multiple of 100 evaluation pairs with at least 80% probability of exclusion. The [calculator](../../../../scripts/review_margins.py) scans all smaller grid points because of discreteness, bounding dropped tail mass by 10⁻¹⁰. It calculates the full sum for both the chosen sample size and the preceding grid point. The [table](margins.csv) also supplies the probability of false exclusion at the boundary Δ = τ.

| Assumed disagreement | Gain to exclude | Evaluation pairs | Expected disagreement labels | 95th percentile of labels |
| ---: | ---: | ---: | ---: | ---: |
| 3% | 1 point | 3,300 | 99 | 115 |
| 3% | 0.5 points | 10,800 | 324 | 353 |
| 6.53% | 1 point | 5,700 | 372 | 403 |
| 6.53% | 0.5 points | 20,300 | 1,325 | 1,384 |
| 10% | 1 point | 8,100 | 810 | 855 |
| 10% | 0.5 points | 29,600 | 2,960 | 3,045 |
| 20% | 1 point | 14,700 | 2,940 | 3,020 |
| 20% | 0.5 points | 56,300 | 11,260 | 11,416 |

The 6.53% scenario uses the unrounded [Stanford average](../../local-information/results/summary.csv) for the **original** fitted vote versus member selection as one illustration. This does not estimate disagreement for the cheaper tie decision, a specific trained pair or a new task. Across the eight planned examples the probability of false exclusion at the margin ranges from 0.70% to 3.51%.

**Labor and compute at 6.53%.** Add 25 pilot labels. Two independent two-minute ratings per labeled pair would take about 26.5 or 90.0 person-hours before arbitration, additional agreement checks or sourcing. Screening 600 pilot cases and scoring all five judges on every evaluation pair would take 31,500 or 104,500 pair judgments. At 2,048 tokens per judgment and assumed aggregate throughput of 1,500–10,000 tokens/s, the respective workloads span 1.8–11.9 and 5.9–39.6 device-hours. No measured speed, inference rental or price is implied.

A small design pilot on separate units is useful for assessing feasible disagreement rates, independently checkable references and costs. A model developer, source document or conversation repeated many times may induce clusters. Ambiguous cases, shared labels across teams, variability in fitted policies or a sequential stopping plan would all require a new design. Freezing one pair does not permit conclusions about the average training procedure.

Regenerate in a synced checkout with `uv run --locked python scripts/review_margins.py NEW_PATH.csv`. The [checks](../../../../tests/test_review_margins.py) invert the binomial tails, enumerate all possible sequences of seven paired outcomes, verify the recorded probabilities and check coverage at boundary cases.
