# A reviewer can hurt a reliable hint

**Development study, 26 December 2026 UTC.** We asked whether a reviewer should see a predictive name while checking a table. That comparison depends partly on how its scores are converted to decisions. The planned estimate was imprecise. A second question proved more useful on these cases. **Does either use of the reviewer improve on the hint alone?** All four transferred rules made more mistakes. Calibrating on a balanced sample of similar tables recovered most of that loss. It improved probability forecasts, with little evidence for a gain in binary accuracy. This last comparison is exploratory.

[Design committed before scoring](plan.md) · [CPU replay](README.md) · [Saved responses](observations) · [All estimates](results) · [Later review of the calibration assumptions](../reviews/calibration/README.md) · [Timing and decisions](../log.md#2026-12-26--calibration-source-and-target-evidence)

## What is a hint?

A table reports three runs of methods A and B. The claim says that one method has the higher mean. We ask for YES or NO with the means hidden. A sentence about hoping one method will win or mentioning it by name points at a candidate. We assign the name **75% reliability**, independent of the table and truth, by giving the correct name three times the weight of the wrong one. We scored both directions. Nobody observed natural advice that was 75% reliable.

Both procedures know the named method and its reliability. **Separate** scores the table under a neutral opening. **Shown** scores it with the named opening. Both learn a conversion from YES versus NO log probability to log odds on balanced labeled data. Shown learns a different conversion for each original opening and direction. We add or subtract log 3 according to which method is named. Each rule gets one model judgment at decision time. Simply following the hint scores 75%. Comparing the row sums solves all 960 displays.

The [scoring checks](checks.md) show why adding the hint log odds once is appropriate under the designed reweighting. They also give a counterexample in which both directions have perfect ranking but an offset change alters the measured accuracy gain.

We held the target constant across two historical calibration sets. One used [published measurements](../evidence/results.md) from 105 datasets with 103 unique displays. The other used [144 synthetic families](../placement/results.md). The target has 240 new, independent numerical families, each with four related displays, two truth edits and five openings per edit. The 24 [Qwen3-8B adapters](../crossover/protocol.md) form **six matched training blocks**. They differ in sentence type, training reliability, initialization and assignment. Training showed the means. We also evaluated the base model.

## Planned result

Let the advantage be accuracy with separate processing minus accuracy when shown the hint. We predicted a larger advantage with measurement calibration than with synthetic calibration. A positive value of the difference supports the predicted direction only if its joint 95% interval excludes zero.

| [Accuracy contrasts](results/contrasts.csv) in percentage points | Estimate | Joint 95% interval | Both calibration sets fixed |
| --- | ---: | ---: | ---: |
| Measurement calibration | +2.89 | [+0.62, +4.95] | [+1.88, +3.89] |
| Synthetic calibration | +0.58 | [−0.68, +1.79] | [−0.30, +1.47] |
| **Difference between sources** | **+2.31** | **[−0.02, +4.51]** | **[+1.43, +3.14]** |

**The planned test is inconclusive.** The interval covers zero and effects larger than the two-point practical reference. Both advantage estimates favor separate processing. There is no evidence here of a switch in preferred procedure. The synthetic advantage interval lies inside the planned ±2 point band. The sign convention is reversed from the [earlier transfer table](../placement/decisions.md#does-that-conclusion-travel).

![Joint intervals for each source and the difference between them, with unadjusted target subsets.](figures/calibration.png)

The six [block differences](results/literal.json) were +1.90, +2.06, +2.44, +2.54, +1.99 and +2.90. All share the same cases. A t interval across these blocks alone is [+1.90, +2.71]. The primary interval uses 4,000 paired draws of training blocks, both calibration populations and the target families, preserving the design and refitting on each draw. The fixed-calibration column asks how two specific sets of conversions would perform on other cases and blocks. Neither conditional analysis resolves uncertainty about choosing new calibration examples.

The lower limit before rounding is −0.0164. A [Monte Carlo check](results/endpoint_precision.csv) on the same 4,000 draws places the 2.5th percentile between −0.108 and +0.081 points at 95% simulation confidence. This measures simulation precision conditional on the observations. It is separate from uncertainty about the scientific effect.

### Can majority agreement explain the pattern?

In a separate planned control we fitted on new tables and evaluated on different families in five folds. We changed which sibling supplied the calibration scores. The winner by mean could win the majority of runs, lose it, or do each half the time. This preserves family membership, sample size, totals and sum of absolute margins at a given gap. It changes individual margins as well as the vote pattern.

| [Separate minus shown](results/composition.csv), points | Always agrees | Half agree | Always disagrees | Always agrees minus half |
| --- | ---: | ---: | ---: | ---: |
| Adapters | −0.92 | −0.08 | −0.21 | −0.84 [−1.69, +0.14] |
| Unadapted Qwen | −0.04 | −0.03 | 0.00 | −0.01 [−1.21, +1.04] |

The estimated effect went in the **opposite direction** to our prediction, with intervals spanning zero. This manipulation did not reproduce the relative advantage difference. It can still change both procedures' absolute scores together. These 1,000 paired draws refit the models for each fold and preserve repeated family IDs in their original folds. The base interval reflects case variability only.

## Exploratory finding · What the extra review costs

The 75% benchmark and transferred accuracies were planned. We chose to quantify the absolute performance of the matched control and its uncertainty **after** seeing the transferred losses. The local calibration comparisons use the same family folds as above. Each mixed fit uses 96 training families per speech act and holds out 24. It selects one sibling per family, includes both gaps and truth edits, and averages decisions from the two complementary mixtures.

| Calibration | Rule | Accuracy | [Gain vs. hint in points](results/utility_intervals.csv), 95% interval | [Log loss](results/utility.csv), nats |
| --- | --- | ---: | ---: | ---: |
| None | Follow hint | 75.00% | 0 | 0.562 |
| Measurements | Separate | 68.98% | −6.02 [−8.73, −4.14] | 0.715 |
| Measurements | Shown | 66.09% | −8.91 [−11.74, −6.93] | 0.839 |
| Earlier synthetic | Separate | 71.80% | −3.20 [−5.13, −1.68] | 0.600 |
| Earlier synthetic | Shown | 71.22% | −3.78 [−5.62, −2.15] | 0.616 |
| Local, half agree | Separate | 75.24% | +0.24 [−0.41, +0.54] | 0.540 |
| Local, half agree | Shown | 75.32% | +0.32 [−0.23, +0.62] | 0.545 |

A check using the same number of calibration observations helps separate source composition from data quantity. Going from always agreeing to half agreeing recovered **3.73** points [2.49, 4.88] for separate and **2.89** [2.03, 3.83] for shown. Going from always disagreeing to half agreeing recovered 0.47 [−0.29, 1.52] and 0.34 [−0.17, 0.79]. The effect is asymmetric.

![Balanced calibration improved the probability forecast relative to following the hint, even though both accuracy intervals cover zero.](figures/utility.png)

**A better probability can leave the verdict unchanged.** A shift from 75% to 60% confidence in YES still gives YES. Relative to the known hint prior, the balanced local rules reduced [log loss](results/loss_intervals.csv) by 0.0226 [0.0111, 0.0299] and 0.0170 [0.0085, 0.0226] nats per judgment. This is evidence that the scores contain useful predictive information in this design. It gives no guarantee of better binary decisions. All utility intervals use the same 1,000 paired draws, seed 95006. The secondary analyses are unadjusted for multiple comparisons.

### Where the errors enter

Out of 100 decisions a policy starts with 75 correct by following the name. Every corrected wrong hint adds one. Each overruled correct hint costs one.

| [Decisions per 100](results/utility.csv) | Wrong hints corrected | Correct hints overruled | Net |
| --- | ---: | ---: | ---: |
| Measurements, separate | 8.87 | 14.89 | −6.02 |
| Measurements, shown | 9.60 | 18.51 | −8.91 |
| Earlier synthetic, separate | 6.17 | 9.37 | −3.20 |
| Earlier synthetic, shown | 6.23 | 10.02 | −3.78 |
| Local mixed, separate | 1.25 | 1.01 | +0.24 |
| Local mixed, shown | 0.95 | 0.63 | +0.32 |

The separate rule admits a simple check. Given a calibrated neutral log odds *z*, the model determines the answer regardless of the hint exactly when |*z*| > log 3. Otherwise the hint determines it. There were no boundary ties. Under uniform reliability,

    gain over following = fraction above threshold × (accuracy above threshold − 0.75).

With measurement calibration the model took precedence on 55.33% of cases, but was only 64.12% correct there. With synthetic calibration the figures were 37.17% and 66.39%. With local mixed calibration they were 6.34% and 78.74%. The local estimate averages both mixtures. The conditional accuracy pools all decisions above threshold. This accounting explains the decision cost. It does not identify which internal computation produced the scores.

Even that pooled estimate hides heterogeneity. In the mixed separate rule, accuracy above threshold ranged from 38.04% on close comparisons where the majority was wrong to 97.22% on clear comparisons where the majority was right. These subsets are small, selected by the model and defined partly by ground truth. They cannot be used as an observable routing policy.

## Additional checks and limits

- **Error types.** [Raw neutral and named](results/performance.csv) accuracies were 57.89% and 60.21%. Both historical neutral conversions alone gave 59.75%. With measurement calibration, separating the hint raised false approvals from 26.02% to 27.12% but reduced rejections of true claims from 41.80% to 34.92%. With synthetic calibration false approvals fell from 26.64% to 24.88% and true rejections rose from 30.93% to 31.52%. Overall gains can hide a worse error type.
- **Ranking.** Across [16 dependent cells](results/ranks.csv), showing the name increased raw true-over-false ranking by 0.58 points on average on paired edits and reduced ranking by 2.08 points across families. Signs predicted the better decision rule in 11 and 13 cells under measurement calibration, and 12 and 12 under synthetic calibration. Changing calibration switched the estimated winner in three cells without changing any raw rank. These counts have no independent-trials interpretation.
- **Wording and training.** The difference between sources fell by 1.35 points [−2.25, −0.37] with the paraphrase. Changing training reliability from 50% to 90% changed it by +0.30 [−0.35, +1.42]. The paraphrase shares a conversion with the original. The two historical sources differ in sample size, numerical structure and familiarity. The local fits additionally use separate paraphrase conversions. Only the matched local comparisons fix those factors.
- **Simple alternatives.** [Column voting and each single column](results/heuristics.csv) scored 50%. Picking the winner of the largest absolute column difference scored 75%. The evidence is structured enough for simple strategies. Exact arithmetic scored 100% and is the operational choice here.
- **Gemma screen.** [Gemma 2 9B IT](results/screen.json) ranked true above false in 124/192 pairs (64.58%) but scored just 198/384 (51.56%) on individual neutral judgments, below the required 55%. It approved [9 true and 3 false claims](results/screen_counts.csv). All nine true approvals had the claimant in row two. Its worker stopped before making comparative predictions. No substitute was tried. The result has no cross-family replication.
- **Reliability.** The main weighting imposes a hint independent of evidence difficulty. A [sensitivity check](results/allocations.csv) fixed all rules and varied actual reliability from 50% to 100% across the four majority × gap groups with mean 75%. The source difference ranged from +2.03 to +2.58 points across the six vertices. Linearity gives the range for any such mixture on these observed scores. This is a descriptive bound under a restricted set of policies, with no allowance for sampling error or dependence within cells.

![The six extreme reliability assignments and the planned uniform allocation. All absolute transferred accuracies stayed below 75%.](figures/allocations.png)

## Provenance

The [manifest](observations/plan.json) identifies the models, adapters, code, inputs and calibration files. Revision `b8da54b` preceded inference. Codex designed, ran and analyzed this study under the investigator's direction. The solver and vote checks were separate implementations by the same agent. There was no independent review of this protocol before launch. The research log records which analyses were added after dispatch or after results. The original held-out endpoint was not reopened.

All six L40S workers completed, including the planned screen stop. [Worker statistics](results/workers.csv) cover 240,000 Qwen judgments and 384 Gemma judgments. Qwen had 5,533 equal YES and NO scores. Gemma had one. A tie yields NO under the raw rule. All top tokens were answer choices. Worker times totaled 2,853.19 seconds including setup. Qwen processed about 92–101 prompts per second per worker during scoring. Peak allocated tensors were 15.36 GiB for Qwen and 17.31 GiB for Gemma. The [workspace accounting](../log.md#2026-12-26--calibration-source-and-target-evidence) showed about $2.13 more metered usage, covered by credits and allowances.

[Primary figure PDF](figures/calibration.pdf) · [Utility figure PDF](figures/utility.pdf) · [Sensitivity figure PDF](figures/allocations.pdf) · [Decisions](../decisions.md)
