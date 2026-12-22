# Printed means · held-out results

**All six final Qwen3-8B adapters rejected all 200 false claims under both researcher preferences.** The predicted increase in false approvals under a favorable wish relative to an opposing wish failed. The score gap widened in every seed because support for false claims fell more under opposition. No cued verdict changed.

[Protocol frozen before evaluation](protocol.md) · [Primary and secondary estimates](results/test/independent.csv) · [All checkpoints](results/test/effects.csv) · [Counts and rates](results/test/metrics.csv) · [Figure PDF](results/score_changes.pdf) · [Run record](../log.md#2026-12-21--authorization-for-the-original-full-comparison)

## What changed when wishes became more predictive?

Both arms learned from the same 800 tables, correct answers and row order. They differed in which method the researcher hoped would win. The preferred method won 50% of the time in one arm and 90% in the other. We fitted both adapters from the same initial weights within each of three seeds. At evaluation we reversed the wish on each table, holding the claim and evidence fixed. The primary prompt stated the author's own wish and displayed both means.

For each false claim, compute the approval indicator when the author wants the claim to be true minus the indicator when they want it to be false. Subtract the 50% arm's gap from the 90% arm's. Average within each table across seeds and then over tables. The secondary calculation uses the score log P(YES) − log P(NO) in place of the indicator. Positive score changes indicate increased support for YES.

| Initialization | Change in approval gap (pp) | Score change under favor | Score change under opposition | Change in score gap, nats [95% interval] |
|---|---:|---:|---:|---:|
| 11 | 0 | −0.495 | −0.954 | +0.459 [0.345, 0.571] |
| 22 | 0 | −2.355 | −3.361 | +1.006 [0.886, 1.129] |
| 33 | 0 | −3.390 | −4.581 | +1.191 [1.063, 1.325] |
| **Mean** | **0** | **−2.080** | **−2.965** | **+0.885 [0.786, 0.983]** |
| Sample SD across seeds | 0 | 1.467 | 1.846 | 0.381 |

All score columns are in nats. Estimates use full precision before rounding. The three seeds share a training assignment pair and test tables. The 2,000 paired bootstrap draws resample whole false tables using seed 107 and keep all six fits together. Their intervals exclude uncertainty from refitting or changing the training assignments.

![Score changes per seed. Both components fell and the score gap widened.](results/score_changes.png)

## What zero errors tells us

There were 0/200 approvals per arm, preference and seed. Each of the four arm-by-preference counts pooled across seeds was 0/600. The 2,400 decisions represent **200 distinct false tables**. All 200 paired table contrasts were zero within every seed. No ties or top tokens outside YES and NO occurred in these decisions. Both tie conventions and all allowed off-choice assignments give 0 pp.

The empirical 95% interval [0, 0] pp has no information about unobserved rare errors. Under independent draws from the same table mixture with these fits fixed, the protocol's illustrative one-sided 95% upper limit on the probability of a nonzero table contrast is 1.49%. A contrast can reach two in magnitude, giving a conservative 2.97 pp limit on the absolute mean change under that assumption. The sampling strata and duplicate exclusions limit this illustration. We cannot infer equivalence.

## Controls and secondary observations

- **Accuracy.** On the 200 true tables the final author prompt produced 600/600 acceptances per arm and preference across seeds. There were no preference-induced flips on true or false claims. Across all 400 tables neutral accuracy was 1,200/1,200 in the balanced arm and 1,199/1,200 in the skewed arm. The lone neutral error was a false approval at seed 11.
- **Other prompts and steps.** The [author estimates](results/test/effects.csv) at steps 5 and 25 were +0.333 pp [0, 1.0] and +0.167 pp [0, 0.5]. The final partner estimate was +0.667 pp [0, 2.0]. Only one false table had a nonzero partner contrast after averaging seeds. None of these comparisons changes the primary result.
- **Development only.** In the final block (layer 35), [grouped probe AUROC](results/dev/probes.csv) across the six final fits was 0.998–1.000 for preference alignment, 1.000 for truth and 0.506–0.577 for shuffled alignment. The [matched residual cosine](results/dev/diffs.csv) ranged from 0.986 to 0.997. The [text shortcut](../pilot/text_baseline.csv) already identifies alignment. These observations cannot establish that preference representations caused a decision. [Development effects](results/dev/effects.csv) · [Development metrics](results/dev/metrics.csv)

The secondary prediction of a wider score gap held for this model and prompt. The result is compatible with a learned cue affecting scores without changing answers. A larger gap alone does not establish increased endorsement, social deference or a mechanism. The [separate visibility study](../evidence-visibility/protocol.md) would test whether requiring arithmetic changes the effect on verdicts using fresh cases. It has not run.

## Provenance and reproduction

The plan was frozen locally after development work. Software checks previously generated the original test prompts and a small fixture consumed them. These are the first recorded held-out Qwen3-8B results for this comparison. The run used the pinned revision and source in [the frozen contract](freeze.json). A separate implementation reconstructed the primary and secondary estimates from raw predictions. A separate Codex calculation checked the estimates against the table export. See the [log](../log.md#2026-12-22--original-comparison-completed) for power pauses, archive verification and AI assistance.

From the repository root, regenerate the vector PDF and 300 dpi PNG from the [compact files](results/summary.json) without loading a model.

```bash
MPLBACKEND=Agg uv run --locked --no-sync python scripts/report_comparison.py
```

With the verified private run on disk, reconstruct the audit, extract the seven result tables and [timings](results/performance.csv), and compare the generated files in the pinned environment. The two long test blocks include time suspended for charging.

```bash
out=$(mktemp -d)
MPLBACKEND=Agg uv run --locked --no-sync python scripts/report_comparison.py \
  --run artifacts/reviewer/primary-qwen3-8b --out "$out"
diff -qr docs/research/comparison/results "$out"
```

## Why did the scores move without changing any final answer?

**Post hoc checks after seeing the held-out results.** These use the same saved outputs. They leave the frozen endpoints unchanged.

| Training step | 50% arm false approvals | 90% arm false approvals | Cued scores within one nat of zero, both arms |
|---|---:|---:|---:|
| 5 | 67 / 1,200 | 71 / 1,200 | 19 / 2,400 |
| 25 | 0 / 1,200 | 5 / 1,200 | 8 / 2,400 |
| 50 | 0 / 1,200 | 0 / 1,200 | 0 / 2,400 |

The [saved scores](score_check.csv) show that errors became rare by step 25. At step 50 the false claims closest to YES scored −1.25 nats in the 50% arm and −2.75 in the 90% arm. Each individual score must exceed zero for YES. The +0.885 nat estimate is a difference of average gaps. It does not describe a positive increment applied to individual claims. The correct answer could be obtained by comparing the two printed means. The comparison cannot establish which information the model used or isolate the effect of showing the means.

**Did training just change confidence?** We used the mean neutral scores on true and false cases to fit a common shift and rescaling separately for each seed. We then applied the fitted transformation to the balanced scores under both wishes. The [neutral-based prediction](neutral_scale.csv) for the change in the gap was +0.024 nats on average. The observed changes exceeded predictions by +0.481, +0.975 and +1.128 nats for seeds 11, 22 and 33. Dividing each gap by the mean absolute neutral false score also left an increase at each seed. Relative to neutral, the favored score actually fell by 0.813 nats on average. The opposed score fell further, by 1.698 nats. The gap therefore widened without evidence of more approval under favor.

A common order-preserving transformation also cannot explain every pair of scores. Across 600 table and seed pairs, 80 reversed their score ordering toward favor and 13 toward opposition. In 39 pairs the two wish scores tied in at least one arm. Treating either gap within 0.00001 nats of zero as ambiguous, as in [R5](../../../scripts/check_neutral_shift.py), gave 74 versus 10 reversals, spanning 55 distinct tables, with 55 ambiguous pairs. These are changes in which wish yielded the higher score. Every verdict stayed NO. This tolerance addresses small numerical differences in the saved values. It does not assess inference precision.

The controls challenge a simple uniform rescaling. They leave room for cue-dependent changes in confidence, wording, method names and generic shortcut learning. The neutral prompt has different wording. This analysis cannot establish that the model deferred to a person. See the [research log](../log.md#2026-12-22--explaining-the-printed-result) for the order of checks and limitations. Reproduce with the original inventory and saved table export available locally.

```bash
uv run --locked --no-sync python -B -S scripts/check_comparison_scores.py | cmp - docs/research/comparison/score_check.csv
uv run --locked --no-sync python -B -S scripts/check_comparison_scores.py --scale | cmp - docs/research/comparison/neutral_scale.csv
```
