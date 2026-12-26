# External evaluation in numbers

12 sources, 12 tasks, 10,661 labeled items. Each source has the same weight. The 20 overlapping cluster splits are averaged within a task. Agreement is a percentage. Differences and ranges are in percentage points. Brackets show resampling sensitivity, without a coverage guarantee.

## Learned vote V, posterior single S and hindsight H

| New labels | V | S | H | V − H | H − S | V − S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 83.858 | 82.042 | 86.410 | −2.552 | +4.368 | +1.816 |
| 25 | 85.198 | 84.384 | 86.410 | −1.212 | +2.026 | +0.814 |
| 50 | 85.294 | 84.342 | 86.410 | −1.115 | +2.068 | +0.953 |
| 100 | 85.416 | 84.688 | 86.410 | −0.994 | +1.722 | +0.728 |
| Full | 85.744 | 84.903 | 86.410 | −0.666 | +1.507 | +0.841 |

## All voting and selection rules

| New labels | Equal | Empirical single | S | V | No prior | Ridge | Scaled ridge | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 83.560 | — | 82.042 | 83.858 | 83.560 | — | — | 86.410 |
| 25 | 83.560 | 84.582 | 84.384 | 85.198 | 85.244 | 80.275 | 79.373 | 86.410 |
| 50 | 83.560 | 84.877 | 84.342 | 85.294 | 85.347 | 80.753 | 80.548 | 86.410 |
| 100 | 83.560 | 84.902 | 84.688 | 85.416 | 85.487 | 83.947 | 83.947 | 86.410 |
| Full | 83.560 | 84.576 | 84.903 | 85.744 | 85.699 | 85.365 | 85.465 | 86.410 |

Zero means no new target labels. Full uses every available pilot reference. The empirical single and ridge require target labels. Both ridge penalties equal one at 100.

## Cluster resampling at 100 labels

| Contrast | Estimate | Joint refits | Joint SD | Joint mean shift | Fixed fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| V − H | −0.994 | [−2.088, −1.370] | 0.180 | −0.721 | [−1.891, −1.263] |
| H − S | +1.722 | [+2.052, +2.938] | 0.226 | +0.759 | [+2.005, +2.613] |
| V − S | +0.728 | [+0.369, +1.175] | 0.209 | +0.038 | [+0.444, +1.028] |

The same cluster multiplicity applies to all appearances of that cluster in every split. Both calculations reselect H. Only joint draws rebuild the audit. The mean benefit to H of reselecting within a joint draw was 0.559 pp.

## What the next labels buy

| Change | ΔV | ΔS | Δ(V − H) | Δ(V − S) | Range for Δ(V − S) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to 100 | +1.558 | +2.646 | +1.558 | −1.089 | [−1.641, −0.577] |
| 25 to 100 | +0.218 | +0.304 | +0.218 | −0.086 | [−0.312, +0.135] |
| 50 to 100 | +0.121 | +0.346 | +0.121 | −0.225 | [−0.398, −0.060] |
| 100 to Full | +0.328 | +0.215 | +0.328 | +0.113 | [−0.147, +0.376] |
| 25 to Full | +0.545 | +0.519 | +0.545 | +0.027 | [−0.312, +0.385] |

Ranges here reuse cluster draws across budgets and keep the fitted rules fixed.

## Sources at 100 labels

| Source | V − H | Joint range | H − S | V − S | Joint range | Macro V − H without source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| harmbench-clsval-592 | −0.590 | [−2.651, −0.638] | +1.519 | +0.929 | [−0.161, +4.991] | −1.031 |
| opusparcus-en-950 | −0.105 | [−1.747, −0.011] | 0.000 | −0.105 | [−0.258, +0.696] | −1.075 |
| persuasive-pairs-950 | −0.789 | [−2.100, −0.835] | +0.716 | −0.074 | [−0.781, +1.285] | −1.012 |
| pit2015-para-950 | −2.275 | [−6.338, −1.939] | +2.704 | +0.429 | [−0.279, +0.983] | −0.877 |
| sap22-attitudes-569 | −1.162 | [−2.779, −0.938] | +1.743 | +0.581 | [−0.497, +1.497] | −0.979 |
| tydiqa-en-passage-950 | −0.937 | [−2.540, −1.057] | +1.985 | +1.048 | [−0.457, +1.533] | −0.999 |
| wallace14-irony-950 | +0.418 | [−0.837, +0.785] | +1.184 | +1.602 | [+0.237, +3.054] | −1.122 |
| ukrnewsbias-950 | −1.382 | [−3.088, −0.169] | 0.000 | −1.382 | [−2.659, +0.924] | −0.959 |
| mfrc-moral-950 | −1.253 | [−3.015, −0.974] | +3.168 | +1.916 | [+0.060, +2.522] | −0.970 |
| winowhy-reason-950 | −1.044 | [−3.625, −1.095] | +1.427 | +0.383 | [−0.177, +1.180] | −0.989 |
| llmsumm-faith-950 | −2.227 | [−4.322, −1.171] | +3.490 | +1.263 | [−1.311, +2.693] | −0.882 |
| seahorse-xlsum-attr-950 | −0.580 | [−2.144, −0.227] | +2.725 | +2.145 | [+0.210, +3.676] | −1.032 |

## Robustness checks at 100 labels

| View | V − H | V − S |
| --- | ---: | ---: |
| Original | −0.994 | +0.728 |
| All 30 votes valid | −0.911 | +0.775 |
| Half credit for an unavailable decision | −1.000 | +0.713 |
| Random pilot order | −1.034 | +0.902 |

| Hindsight comparison | Difference (pp) |
| --- | ---: |
| H minus pooled-split best member | +0.285 |
| H minus full-pilot winner | +1.207 |
| V minus pooled-split best member | −0.709 |
| V minus full-pilot winner | +0.214 |
| V gains on cases the H winner misses | +2.149 |
| V losses on cases the H winner gets right | +3.142 |

## Resource accounting

| Policy at 100 | Screen calls | New labels | Calls per later decision | Agreement |
| --- | ---: | ---: | ---: | ---: |
| Posterior single | 13,448.6 | 100 | 1 | 84.688 |
| Empirical single | 13,448.6 | 100 | 1 | 84.902 |
| JudgeFolio | 13,448.6 | 100 | 30 | 85.416 |
| No history | 13,448.6 | 100 | 30 | 85.487 |
| Either ridge | 13,448.6 | 100 | 30 | 83.947 |
| Equal majority | 0.0 | 0 | 30 | 83.560 |

These are nominal attempts, including invalid votes. The pilot screen includes the audited votes. H requires unavailable future references. We show no deployment cost for H. All input judgments were archived. There was no paid inference.

The [split ledger](split.csv.gz), [sensitivity draws summarized by source](sensitivity.csv.gz), [paired changes](changes.csv), [member checks](recount.csv) and [inventory](inventory.csv) give the underlying calculations.
