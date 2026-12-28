# EA1 independent pipeline review

28 December 2026 UTC. I examined the locked code and aggregate tables, tested synthetic inputs and checked the corrections at `9cadd79`. I used no case files, inference or network services. These checks evaluate estimator behavior and consistency of the released aggregates. The [separate scalar recount](turnover.py) covers the underlying public records.

**Finding.** The pair scores improve on the original bridge in this replay. The evidence for fitting extra terms is weak. Changing the access regime to allow both panels on half the groups gives a much larger improvement. The most consequential concern is finite interval calibration under clustered rare errors.

## What the calculations support

Under the three-call budget, the [exact assignment SDs](../results/assignment.csv) below are per 1,000 inputs. The first summary averages three SDs. The second takes the square root of the sum of three variances divided by nine, for independent assignment across tasks.

| Design | GSM8K | SVAMP | GQA | Mean SD | SD of equal-task contrast |
|---|---:|---:|---:|---:|---:|
| Original bridge | 9.371 | 14.708 | 29.455 | 17.845 | 11.410 |
| Fitted pair score and proportions | 5.131 | 7.192 | 18.110 | 10.144 | 6.717 |
| Fitted proportions alone | 4.910 | 6.602 | 18.403 | 9.972 | 6.720 |
| Balanced pairs | 4.977 | 6.721 | 18.501 | 10.066 | 6.768 |
| Both panels on a random subset | 2.146 | 3.508 | 6.137 | 3.930 | 2.462 |

The fitted pair design was inconclusive in 95.74%, 95.44% and 87.56% of the respective assignments. The paired subset remained inconclusive in 97.58%, 98.46% and 54.74%. A smaller variance alone does not guarantee a higher decision rate under these approximate intervals. Sampling new sources adds variability. The equal-task SEs then become about 7.153 and 3.480 per 1,000 for the two methods.

The [full-information estimate](../results/estimates.csv) is +5.053 per 1,000, with a pointwise source bootstrap range of [+0.093, +9.778]. Only GQA has a large positive shift. The lower endpoint warrants caution. In 5,000 draws the 2.5th percentile has Monte Carlo uncertainty on the order of 22 ranks either way at 95% confidence. This range also holds the three tasks fixed. In the [transport exercise](../results/transport.csv), the observed frequencies of nonzero differences on GSM8K and SVAMP are only 8/1,319 and 6/700. A contrast of either sign at 10 per 1,000 is impossible at those frequencies.

## A null with 25.05% false directions

This constructed example matches the SVAMP input count, group count and largest group size. It makes no assertion about the observed grouping. Among 467 groups, take 240 singletons, 226 pairs and one group of eight. Seven singletons each have one new-only error. The large group has seven old-only errors and one tie. All remaining items tie. The true rate difference is zero.

Assign 233 groups to paired evaluation. The nominal 95% normal interval declares a direction exactly when the sample misses the large group and captures at least four positive singletons. The exact probability is

$$
\sum_{k=4}^7\frac{\binom{7}{k}\binom{459}{233-k}}{\binom{467}{233}}
=0.25053533.
$$

The estimator remains unbiased and its assignment variance agrees with enumeration. Even an upward bias in the average variance estimate cannot protect against a rare, influential omitted group. The exact iid sign guarantees require independent draws and their specified randomization. A random subset of source groups has a different sampling law.

A second synthetic example explains a sensitivity of `eight`. With 40 groups of size one and 40 of size two, all votes correct and ten groups per arm, the dense score assigns a constant of +1/6 or −1/6 per item. The group totals vary with size. Assignment SD is 50.004 per 1,000 despite perfect accuracy. Subtracting each known arm constant per input would preserve the summed contrast and remove that example's variance. This would be a different fixed-quota rule. The locked calculation is unchanged.

## Access, cost and stability

* I found no dependence of any tested score or set radius on withheld labels or unused roles after fixing the allocation. The simulator uses complete outcomes to evaluate the designs. The budget based on price uses aggregate potential review rates, and the equal-label fraction requires an analogous oracle. These comparisons cannot set a guaranteed live spending limit.
* In the first replay, floating-point truncation omitted one group from 41 secondary three-call allocations. The corrected [resources](../results/resources.csv) retain the whole frame for every eligible one-panel design. Separately, 100 positive lean signs originally gave an inverted interval [1.719, 1]. Projecting both limits onto feasible support fixed this without changing sign decisions.
* The SVAMP equal-label audit has two audited groups per endpoint, the minimum allowed. Expected labels are 28.788 against 23.450 for the fitted pair design, a 22.8% overshoot. Its empirical interval coverage is 81.22%. The fractional comparison and rounded implementation must be distinguished.
* In the [constructed 5% outage](../results/stress.csv) of the last role on mixed panels, the SVAMP fitted pair score shifts by +4.573 per 1,000. The expected sign flips from −2.857 to +1.716. A/A clones exhibit a similar +4.578 shift. Order dependence here uses hypothetical input-level propensities. No measured temporal drift or group-preserving assignment is implied. In [label sensitivity](../results/labels.csv), `min_to_zero` means the fewest changes needed to reach **or cross** zero. An odd number of conflicting binary releases can preclude exact equality.
* The development simulations and finite replays use separate procedures but share three integer seed values, 731420–731422. Sizing was deterministic. Keep the results as separate diagnostics.

## Reproduction

From the repository root run

```sh
artifacts/reviewer/expansion/venv/bin/python -B -m studies.escalation_audit.reviews.validation
```

The [checker](validation.py) passed 223 arm-specific mask and expense checks across 30 synthetic designs, 5,040 unequal-group assignment permutations, 24 short-horizon sign laws, 36 perturbation cells and 3,201 label configurations. It checked 1,218 matched assignment and expense records and the confidence bounds for 182 development simulation cells. For 56 iid cells it independently reconstructed active-count masses by recurrence and critical sign counts by incomplete-beta bisection using the published activity rates. All gate decisions agreed.
