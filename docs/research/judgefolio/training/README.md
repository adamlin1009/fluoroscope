# Feasibility on whole training sources

**Development only.** We held all tasks of one source out of the training prior, in turn, across 75 tasks from 56 sources. Seven targets had no usable same-family history. The three published scalar constants were calibrated upstream using the training set, so the rehearsal is not external validation. Tasks within a source count equally and every source has weight 1/56. The [inventory](inventory.csv) records exclusions, training pools, seeds, missingness and effective cluster counts.

## Does more supervision favor the vote?

| New audit labels | Vote V | Posterior single S | Hindsight H | V − H | H − S | V − S |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 82.308 | 80.315 | 84.720 | −2.411 | +4.404 | +1.993 |
| 25 | 83.487 | 82.608 | 84.720 | −1.232 | +2.111 | +0.879 |
| 50 | 83.747 | 82.836 | 84.720 | −0.973 | +1.883 | +0.910 |
| 100 | 83.912 | 83.157 | 84.720 | −0.808 | +1.562 | +0.754 |
| Full pilot | 84.158 | 83.485 | 84.720 | −0.561 | +1.235 | +0.674 |

[Source means](source.csv) · [Macro means](macro.csv) · [All splits](split.csv.gz) · [Paired changes](changes.csv). Scores are percentages and differences are percentage points here. CSVs store fractions. The vote improved with labels but the selected single improved more between zero and 100. At 100 the vote outranked S on 42/56 sources and H on 6/56. The training [screen](screen.json) tests the decision code. It cannot decide the external result.

## Three different winner effects

1. **Noise in the maximum.** Take each training task as an empirical population of clusters. For a simulated assessment set $b$, let $a_{bj}$ be member $j$’s item-weighted agreement. Compute $\operatorname{mean}_b\max_j a_{bj}-\max_j\operatorname{mean}_b a_{bj}$. This nonnegative difference measures convexity of the maximum. Separately record how far the ex ante performance of the observed winner falls below the strongest mean. The excess over the selected member's expected score combines both. Unequal cluster sizes can shift even fixed-member means. [All simulations](maximum.csv) report the residual, including Monte Carlo noise. Use 1,000 draws per training task at each distinct assessment cluster count, nested from one stream, all 30 votes together. Across sources [gaps](sizes.csv) ranged from 0.46 pp at 475 clusters to 4.96 pp at 17. At 17 many donors also supply far fewer *items* than the target. This extreme is a stress test. The numbers must not be subtracted from external H.
2. **Selection on disjoint clusters.** H minus the assessment agreement of a single chosen on the full pilot, treating missed votes as errors, averaged 1.104 pp on the actual splits. This includes regret from selecting the wrong member. V beat that disjoint winner by 0.296 pp. Letting H reselect a different winner per split instead of using one task-wide winner of the 20 mean scores added 0.285 pp. Both hindsight measures are infeasible at deployment.
3. **Reselecting inside resampling.** Pick 12 [distinct training sources](matches.csv) using only row and cluster counts. Minimize the sum of squared log size ratios to the external metadata by assignment, using the closest task of each source. On this layout, V − H was −0.920 pp. In 120 paired whole-cluster refits per task, the mean moved −0.752 pp. Allowing H to reselect on each draw rather than keeping the original winner contributed −0.616 pp to that shift. The rest includes refitting, repeated audit slots and unequal sizes. There is no general factor-of-two correction.

## Resolution and limits

The [planning calculation](resolution.csv) gave within-layout SDs of 0.151 pp with fits fixed and 0.167 pp after joint refitting. A 2.5th percentile 1.084 pp below the observed score would make the lower-quantile gate slightly harder than the one-point gate. If this spread and shift were fixed and the observed estimate varied normally, a contrast around 1.22 pp would clear those two gates about 80% of the time. This is a local approximation ignoring vetoes, uncertainty in the shift and changes in winner identities. It is **not** a power guarantee for other sources or a population effect. Between-source SD of observed 100-label differences was 0.847 pp across all 56 sources. The operational comparison is feasible. Estimating the minimum supervision needed to beat a latent best model is out of reach here.

The [independent calculation](recount.csv) rebuilt all source exclusions, posterior means and split orders, then solved a nonnegative least-squares problem in place of the upstream constrained optimizer. The fitted weights differed by less than 0.000002 each. No primary decisions changed across 7,500 point fits and 180,000 joint refits. The [source-level sensitivities](sensitivity.csv.gz) preserve a cluster's identity across splits within a task. Training tasks of a shared source have separate local cluster IDs. The external design has one task per source.

## Reproduction check

A fresh run from [addab3a](https://github.com/adamlin1009/review-or-resample/commit/addab3ab416798fbb6af5d86067554f5b26e03fc) finished in 160.91 seconds on the local CPU. The incremental rehearsal and this clean replay produced byte-identical content for all 450 raw analysis files, 18 data and table files and ten PDF/PNG files. The [clean provenance record](provenance.json) lists stage times, environment and raw checksums. The operating system reported a maximum resident set size of 838,336,512 bytes. A peak per process is not the combined footprint of the entire process tree.

```sh
bash scripts/judgefolio.sh train
```

See the [generated tables](tables.md). Training duplicates of the five figures can be regenerated into a private output directory with `bash scripts/judgefolio.sh figures docs/research/judgefolio/training artifacts/training-figures`.
