# EA1 independent scalar recount

**28 December 2026 UTC.** All 38,178 checked fields in 3,630 aggregate rows agree after the integer-budget correction. The bridge, fitted triple design and paired comparison matched in the initial run as well. The new panel's equally weighted contrast on the three turnover tasks was **+5.053 wrong automatic releases per 1,000 inputs**. GQA contributed most of that difference. The two math tasks had opposite signs.

## Census and conditional assignment precision

Each wrong count is the number of incorrect unanimous releases if that whole panel handled all inputs. The link is the two-voter panel 1, 5. The last four columns give exact assignment SDs per 1,000 inputs under the same ceiling of three model calls per available input in expectation. The bridge uses fewer calls. Pairing spends six calls on each assigned input and samples at most half the source groups. Every other design in this table assigns the full frame.

| Roster and task | Inputs | Groups | Old wrong | New wrong | Link wrong | Bridge SD | Fit SD | Balanced SD | Paired SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pilot StrategyQA | 1,603 | 1,603 | 195 | 170 | 216 | 23.673 | 14.430 | 15.225 | 7.663 |
| Pilot MMLU | 1,534 | 1,534 | 166 | 125 | 209 | 33.697 | 20.276 | 21.878 | 8.747 |
| Turnover GSM8K | 1,319 | 1,319 | 20 | 22 | 26 | 9.371 | 5.131 | 4.977 | 2.146 |
| Turnover SVAMP | 700 | 467 | 14 | 12 | 16 | 14.708 | 7.192 | 6.721 | 3.508 |
| Turnover GQA | 2,000 | 1,725 | 131 | 164 | 369 | 29.455 | 18.110 | 18.501 | 6.137 |
| Turnover Jigsaw | 1,500 | 1,500 | 295 | 163 | 408 | 25.381 | 13.981 | 14.672 | 7.615 |
| Composition GSM8K | 1,319 | 1,319 | 19 | 11 | 25 | 11.273 | 6.420 | 5.473 | 3.031 |
| Composition SVAMP | 700 | 467 | 13 | 8 | 18 | 16.717 | 8.279 | 7.798 | 3.777 |
| Composition GQA | 2,000 | 1,725 | 175 | 223 | 393 | 29.850 | 18.070 | 18.818 | 7.567 |
| Composition Jigsaw | 1,500 | 1,500 | 284 | 112 | 380 | 25.222 | 14.442 | 15.380 | 8.443 |

The primary average excludes the pilots, the Jigsaw proxy and the composition stress on reused inputs. For task SDs $s_i$ the typical-task summary is $\sum s_i/3$. Independent assignments give SD $\sqrt{\sum s_i^2}/3$ for the equally weighted contrast. These summaries reverse the small fitted versus balanced difference.

| Summary per 1,000 | Bridge | Fit | Balanced | Paired |
|---|---:|---:|---:|---:|
| Mean of task SDs | 17.845 | 10.144 | 10.066 | 3.930 |
| SD of mean contrast | 11.410 | 6.717 | 6.768 | 2.462 |

Both triple designs improve on the bridge throughout the table. Pairing has the smallest SD of the four in every row. The fitted design loses to balanced assignment on both math tasks, and gains on GQA. These conditional SDs quantify variation from assigning this fixed bank. Population uncertainty and directional decision rates require separate analysis.

## Costs and access

The following counts use the actual integer quotas and average over source assignment. Fractional labels occur because a given policy sees a random subset. Price is labels plus 0.01 per model call. The paired count includes only changed actions. It excludes common handoffs and service for unsampled inputs.

| Turnover task | Bridge labels | Fit labels | Paired labels | Paired conflicts | Bridge price | Fit price | Paired price |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 34.01 | 38.97 | 18.99 | 0 | 69.19 | 78.54 | 58.53 |
| SVAMP | 20.68 | 23.45 | 12.97 | 0 | 39.35 | 44.45 | 33.93 |
| GQA | 956.67 | 1,151.50 | 272.34 | 4.00 | 1,010.00 | 1,211.50 | 332.31 |

Only the full-bank turnover GQA comparison had conflicts among the primary tasks. Eight inputs had different releases, including one with two wrong answers. The one-sided contribution was +36, giving a shadow identified set of $[28,44]/2000$ or **[14, 22] per 1,000**. Both math banks had singleton census sets. Sampling uncertainty still applies.

On GQA, 537 inputs had exactly one release. Only about half those references would arise from one randomly live endpoint. The paired conflict count treats a label on either handoff as available. It understates supplemental work in that single-live setting. Also, matching the pilot's price uses the full bank's marginal review and joint change frequencies to plan quotas. That comparison and the equal-label control are retrospective. Under the fractional service assignments, the bridge would add 36.92 wrong releases per 1,000 GQA inputs and the fitted design would add 4.31, relative to replacing mixed traffic by a 50–50 endpoint split.

## Reproduction and limits

Run [turnover.py](turnover.py) from the repository root with the six local ProEval CSVs present.

```bash
artifacts/reviewer/expansion/venv/bin/python studies/escalation_audit/reviews/turnover.py
```

The script uses the Python standard library. It checks the [frozen configuration](../frozen.json) digest from [the lock](../contest.md) at `d2ee661`. It imports no study implementation. I used the specified story normalization, nuisance-cell order and quota tie rule. I derived the mixed-arm order from the pilot price vector and checked the first principal SDs before inspecting the remaining comparator conventions. This was a separate implementation with access to the protocol and code.

I parsed only indices, grouping metadata, references and the six named predictions per roster. MMLU and GQA metadata use constant-node selection without executing expressions. The six frames contain 8,656 distinct input rows and 14,175 input–roster evaluations. All normalized question strings were disjoint across tasks, even ignoring GQA image identity for that overlap check. SVAMP's largest group had eight inputs and GQA's had four.

I checked each estimator's arm sum before grouping. The two shadow-set scores recover the nonconflicting component and retain unit radius on each conflict. For the exact SD I used unscaled group totals, the sum of squared deviations for each arm divided by its quota, and subtracted the sum of squared deviations of the total score divided by the group count. The multiplier on that variance is $(G/N)^2/(G-1)$. An unused group has zero contribution. Fresh-group SE adds the corresponding centered input-count correction.

The first results lost one group under the three-call budget for `pairs_bal` and `pairs_cap5/20/50` in every ProEval frame. Rounding a cost infinitesimally above three down to an integer sample size caused the discrepancy. [The corrected allocation](../randomization.py) at `9cadd79` retains all groups. I checked quota strings exactly and numeric fields to absolute tolerance $10^{-10}$ or relative tolerance $10^{-12}$.

The script compares [aggregate outputs](../results/) only after the independent calculation. It covers six population rows, eight Jigsaw thresholds by roster, 300 panels, ten joint-action and shadow summaries, 140 traffic rows, 870 point estimates, 1,148 assignment rows and 1,148 resource rows across all budgets. It omits the no-data abstention control, sharp marginal bounds, simulation draws, bootstrap intervals, power gates, fitting and the separate archive. Reading the scoring path showed that routine scores use handoff labels, with deliberate purchases represented separately. This numerical check cannot establish stable behavior across panels, independence of upstream generations or real service costs.
