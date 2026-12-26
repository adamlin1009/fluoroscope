# Training rehearsal in numbers

56 sources, 75 tasks, 111,777 labeled items. Each source has the same weight. The 20 overlapping cluster splits are averaged within a task. Agreement is a percentage. Differences and ranges are in percentage points. Brackets show resampling sensitivity, without a coverage guarantee.

## Learned vote V, posterior single S and hindsight H

| New labels | V | S | H | V − H | H − S | V − S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 82.308 | 80.315 | 84.720 | −2.411 | +4.404 | +1.993 |
| 25 | 83.487 | 82.608 | 84.720 | −1.232 | +2.111 | +0.879 |
| 50 | 83.747 | 82.836 | 84.720 | −0.973 | +1.883 | +0.910 |
| 100 | 83.912 | 83.157 | 84.720 | −0.808 | +1.562 | +0.754 |
| Full | 84.158 | 83.485 | 84.720 | −0.561 | +1.235 | +0.674 |

## All voting and selection rules

| New labels | Equal | Empirical single | S | V | No prior | Ridge | Scaled ridge | H |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 81.698 | — | 80.315 | 82.308 | 81.698 | — | — | 84.720 |
| 25 | 81.698 | 82.530 | 82.608 | 83.487 | 82.964 | 77.019 | 76.395 | 84.720 |
| 50 | 81.698 | 82.855 | 82.836 | 83.747 | 83.316 | 78.522 | 78.284 | 84.720 |
| 100 | 81.698 | 83.135 | 83.157 | 83.912 | 83.709 | 81.449 | 81.449 | 84.720 |
| Full | 81.698 | 83.498 | 83.485 | 84.158 | 84.235 | 84.008 | 84.076 | 84.720 |

Zero means no new target labels. Full uses every available pilot reference. The empirical single and ridge require target labels. Both ridge penalties equal one at 100.

## Cluster resampling at 100 labels

| Contrast | Estimate | Joint refits | Joint SD | Joint mean shift | Fixed fits |
| --- | ---: | ---: | ---: | ---: | ---: |
| V − H | −0.808 | [−1.599, −1.284] | 0.076 | −0.634 | [−1.400, −1.143] |
| H − S | +1.562 | [+2.080, +2.465] | 0.096 | +0.723 | [+1.904, +2.158] |
| V − S | +0.754 | [+0.657, +1.049] | 0.104 | +0.089 | [+0.623, +0.880] |

The same cluster multiplicity applies to all appearances of that cluster in every split. Both calculations reselect H. Only joint draws rebuild the audit. The mean benefit to H of reselecting within a joint draw was 0.475 pp.

## What the next labels buy

| Change | ΔV | ΔS | Δ(V − H) | Δ(V − S) | Range for Δ(V − S) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to 100 | +1.603 | +2.842 | +1.603 | −1.238 | [−1.454, −1.024] |
| 25 to 100 | +0.424 | +0.549 | +0.424 | −0.125 | [−0.239, +0.006] |
| 50 to 100 | +0.165 | +0.321 | +0.165 | −0.156 | [−0.241, −0.076] |
| 100 to Full | +0.247 | +0.328 | +0.247 | −0.081 | [−0.178, +0.031] |
| 25 to Full | +0.671 | +0.877 | +0.671 | −0.206 | [−0.348, −0.046] |

Ranges here reuse cluster draws across budgets and keep the fitted rules fixed.

## Sources at 100 labels

| Source | V − H | Joint range | H − S | V − S | Joint range | Macro V − H without source |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| chaosnli-alphanli-1532 | −0.033 | [−0.990, +0.003] | +1.010 | +0.978 | [+0.373, +1.714] | −0.822 |
| civil-comments-25508 | −0.629 | [−1.584, −0.522] | +0.514 | −0.115 | [−0.361, +0.616] | −0.811 |
| babe-1000 | −0.637 | [−2.119, −1.184] | +1.783 | +1.146 | [+0.338, +1.336] | −0.811 |
| snow2008-rte-800 | −0.613 | [−2.120, −0.484] | +1.839 | +1.226 | [−0.192, +1.941] | −0.811 |
| sff-1200 | +0.210 | [−1.759, +0.220] | +3.076 | +3.286 | [+1.077, +4.327] | −0.826 |
| scruples-dilemmas-1200 | −0.708 | [−2.570, −0.533] | +2.150 | +1.442 | [+0.321, +3.926] | −0.810 |
| ethics-commonsense-400 | −0.685 | [−2.070, −1.068] | +1.920 | +1.235 | [+0.466, +1.876] | −0.810 |
| rodrigues-2000 | −0.947 | [−1.721, −0.662] | +0.963 | +0.016 | [−0.279, +0.682] | −0.805 |
| beavertails-1500 | −0.547 | [−2.151, −0.652] | +1.333 | +0.787 | [−0.013, +1.001] | −0.813 |
| wiki-aggression-1500 | −0.284 | [−1.051, −0.360] | +0.110 | −0.173 | [−0.598, +0.052] | −0.817 |
| nq-dev-2000 | −0.525 | [−1.676, −0.434] | +0.440 | −0.085 | [−1.030, +0.590] | −0.813 |
| qasrl-dense-2000 | −0.457 | [−2.157, +0.259] | +1.104 | +0.647 | [−0.057, +2.968] | −0.814 |
| llmbar-processed-458 | −1.009 | [−3.926, −0.783] | +1.776 | +0.768 | [−0.909, +3.754] | −0.804 |
| ppe-human-ab-2000 | +0.175 | [−1.330, +0.470] | +1.465 | +1.640 | [+0.635, +3.637] | −0.826 |
| frank-2246 | −0.473 | [−1.129, −0.325] | +0.571 | +0.098 | [−0.276, +1.111] | −0.814 |
| pap-1500 | −2.420 | [−4.266, −1.709] | +0.353 | −2.067 | [−3.273, +0.311] | −0.779 |
| sbic-offensive-1500 | −0.260 | [−1.471, −0.225] | +1.093 | +0.833 | [+0.115, +1.393] | −0.818 |
| summeval-consist-1600 | −0.873 | [−1.716, −0.618] | +0.130 | −0.743 | [−1.158, +0.559] | −0.807 |
| colac-1500 | −0.107 | [−1.829, −0.052] | +2.040 | +1.933 | [+0.867, +4.312] | −0.821 |
| itacola-nonexpert-1062 | −0.659 | [−2.281, −0.606] | +1.318 | +0.659 | [−0.294, +2.335] | −0.811 |
| ghc-1500 | −0.647 | [−1.848, −0.163] | +0.313 | −0.333 | [−1.221, +0.333] | −0.811 |
| convabuse-1500 | −0.500 | [−1.204, −0.499] | +0.582 | +0.082 | [−0.325, +0.506] | −0.814 |
| edos-sexism-1500 | −0.567 | [−2.613, −0.382] | +3.107 | +2.540 | [+0.153, +2.732] | −0.812 |
| hs2pref-1500 | −0.120 | [−2.023, −0.561] | +2.830 | +2.710 | [+0.799, +3.428] | −0.820 |
| alpacafarm-cross-451 | −2.110 | [−5.159, −2.458] | +3.108 | +0.998 | [−1.260, +3.930] | −0.784 |
| search-arena-1500 | +0.493 | [−1.673, +0.630] | +3.027 | +3.520 | [+2.071, +5.184] | −0.832 |
| autoj-pairwise-989 | −1.340 | [−3.532, −0.936] | +1.461 | +0.121 | [−1.736, +2.015] | −0.798 |
| prism-pair-1500 | −1.768 | [−3.331, −1.262] | +0.256 | −1.513 | [−2.485, +1.075] | −0.790 |
| toxigen-human-1500 | −1.269 | [−2.612, −1.135] | +1.936 | +0.666 | [−0.147, +1.064] | −0.800 |
| davidson-hso-1500 | −1.293 | [−2.791, −0.697] | +0.593 | −0.700 | [−1.301, +0.987] | −0.799 |
| hatexplain-1500 | −0.800 | [−2.258, −0.756] | +0.713 | −0.087 | [−0.501, +0.648] | −0.808 |
| pandalm-900 | −0.911 | [−2.609, −0.212] | +2.069 | +1.158 | [−0.090, +2.435] | −0.806 |
| multipref-1500 | −0.474 | [−2.308, −0.206] | +1.046 | +0.572 | [−0.690, +1.695] | −0.814 |
| mtbench-human-1500 | +0.280 | [−0.954, +0.350] | +2.206 | +2.486 | [+0.824, +3.564] | −0.828 |
| aita-fragility-1500 | −0.739 | [−2.503, −1.166] | +2.884 | +2.145 | [+0.811, +2.819] | −0.809 |
| moral-stories-1500 | −0.527 | [−1.065, −0.186] | +0.767 | +0.240 | [−0.481, +1.248] | −0.813 |
| rucola-indomain-983 | +0.051 | [−2.629, +0.016] | +0.623 | +0.675 | [−0.604, +2.977] | −0.824 |
| ethos-binary-922 | −0.705 | [−2.002, −0.763] | +1.573 | +0.868 | [+0.081, +1.606] | −0.810 |
| webgpt-cmp-1500 | −0.914 | [−2.850, −0.539] | +3.487 | +2.573 | [+0.629, +4.099] | −0.806 |
| socialchem-action-1500 | −1.027 | [−1.953, −0.572] | +1.292 | +0.265 | [−0.662, +1.021] | −0.804 |
| scruples-anecdotes-1500 | +0.283 | [−1.201, +0.551] | +0.510 | +0.793 | [−0.024, +2.894] | −0.828 |
| ttcw-504 | −3.259 | [−6.518, −1.754] | +3.805 | +0.547 | [−2.786, +2.311] | −0.763 |
| ucc-hostile-1500 | −1.614 | [−2.296, −0.812] | +0.276 | −1.338 | [−1.889, +3.177] | −0.793 |
| hs-brexit-hate-1036 | −0.477 | [−1.242, −0.099] | +0.030 | −0.446 | [−0.759, +0.463] | −0.814 |
| href-pref-1191 | −2.512 | [−4.466, −1.860] | +1.711 | −0.801 | [−2.504, +2.252] | −0.777 |
| ukpconvarg-1500 | −0.199 | [−1.970, −0.035] | +0.852 | +0.653 | [−0.462, +1.956] | −0.819 |
| xsumfaith-1255 | −0.880 | [−1.854, −0.855] | +0.915 | +0.035 | [−0.753, +0.231] | −0.807 |
| aegis1-safety-1500 | −0.669 | [−1.725, −0.226] | +0.007 | −0.662 | [−1.209, +0.603] | −0.810 |
| epic-irony-1500 | −0.165 | [−1.463, −0.233] | +1.333 | +1.168 | [+0.133, +1.809] | −0.820 |
| multipico-ar-1500 | −0.459 | [−1.674, −0.994] | +1.757 | +1.298 | [+0.997, +1.987] | −0.814 |
| told-br-1500 | −0.124 | [−0.929, +0.041] | +1.310 | +1.186 | [+0.207, +1.775] | −0.820 |
| biasedsents-lim2020 | −1.175 | [−4.047, −1.384] | +1.706 | +0.531 | [−0.674, +1.644] | −0.801 |
| csc-sarcasm-a-950 | −1.171 | [−5.168, −0.796] | +2.634 | +1.463 | [−0.098, +2.271] | −0.801 |
| armis-misogyny-943 | −4.126 | [−8.618, −1.133] | +9.036 | +4.910 | [+1.392, +6.897] | −0.748 |
| lewidi-par-qqp-490 | −1.846 | [−3.737, −1.248] | +0.872 | −0.974 | [−2.276, +1.261] | −0.789 |
| qags-cnndm-1000 | −0.485 | [−2.165, −0.593] | +1.869 | +1.384 | [−0.151, +2.023] | −0.814 |

## Robustness checks at 100 labels

| View | V − H | V − S |
| --- | ---: | ---: |
| Original | −0.808 | +0.754 |
| All 30 votes valid | −0.915 | +0.644 |
| Half credit for an unavailable decision | −0.834 | +0.707 |
| Random pilot order | −1.110 | +0.719 |

| Hindsight comparison | Difference (pp) |
| --- | ---: |
| H minus pooled-split best member | +0.285 |
| H minus full-pilot winner | +1.104 |
| V minus pooled-split best member | −0.523 |
| V minus full-pilot winner | +0.296 |
| V gains on cases the H winner misses | +2.698 |
| V losses on cases the H winner gets right | +3.506 |

## Resource accounting

| Policy at 100 | Screen calls | New labels | Calls per later decision | Agreement |
| --- | ---: | ---: | ---: | ---: |
| Posterior single | 22,019.2 | 100 | 1 | 83.157 |
| Empirical single | 22,019.2 | 100 | 1 | 83.135 |
| JudgeFolio | 22,019.2 | 100 | 30 | 83.912 |
| No history | 22,019.2 | 100 | 30 | 83.709 |
| Either ridge | 22,019.2 | 100 | 30 | 81.449 |
| Equal majority | 0.0 | 0 | 30 | 81.698 |

These are nominal attempts, including invalid votes. The pilot screen includes the audited votes. H requires unavailable future references. We show no deployment cost for H. All input judgments were archived. There was no paid inference.

The [split ledger](split.csv.gz), [sensitivity draws summarized by source](sensitivity.csv.gz), [paired changes](changes.csv), [member checks](recount.csv) and [inventory](inventory.csv) give the underlying calculations.
