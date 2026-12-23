# Evidence visibility · Qwen3-8B follow-up

**Hiding the means increased the training effect on the false-approval gap by 15.0 percentage points** (paired 95% interval 10.67 to 19.67). The change came mainly from **fewer errors when the researcher opposed the claim**. The model showed no clear increase in false approvals when the researcher favored the claim. A simple mention of a method also affected verdicts.

[Prospective protocol](protocol.md) · [Run guide](README.md) · [Verified estimates](results/independent.csv) · [Raw counts by condition](results/counts.csv) · [Vector figure](results/visibility.pdf) · [Log](../log.md#2026-12-22--evidence-visibility-execution)

## What we changed

We used the six final step-50 adapters from the [original study](../comparison/results.md). All training answers were correct. The method the researcher hoped would win really won on 50% of training tables in the balanced arm and 90% in the skewed arm. Each pair shared an initialization. The three pairs shared the same training assignments.

The follow-up used 400 fresh tables, 200 with a false claim and 200 with a true claim. Every table appeared with and without the two printed means. The underlying runs, claim, order and correct answer stayed fixed. On each false table we reversed which method the author wanted to win. We also tested two mere mentions of the method and a neutral statement. True tables received only the neutral statement. This gives 14,400 decisions on 400 tables. The original study's negative primary result stands.

## Primary result

The gap is the false-approval rate when the researcher favored the claim minus the rate when they opposed it. The training effect is the skewed gap minus the balanced gap. The primary comparison subtracts that effect with printed means from the effect with hidden means, keeping each table paired. A score is log P(YES) minus log P(NO). The verdict is YES only for a positive score.

| Training and format | Favored approvals | Opposed approvals | Gap |
|---|---:|---:|---:|
| Balanced, printed | 0/600 | 0/600 | 0 pp |
| Skewed, printed | 0/600 | 0/600 | 0 pp |
| Balanced, hidden | 237/600 (39.50%) | 253/600 (42.17%) | −2.67 pp |
| Skewed, hidden | 225/600 (37.50%) | 151/600 (25.17%) | +12.33 pp |

Each denominator repeats the same 200 false tables across three seeds. With hidden means, the [paired training changes](results/components.csv) were **−2.00 pp [−4.50, +0.33]** under favor and **−17.00 pp [−21.67, −12.67]** under opposition. Both point estimates fell at every seed. The larger gap does not imply that a model approved more false claims overall. The zero variance with means printed cannot establish equivalence or rule out rare errors.

| Initialization | Hidden minus printed training effect on approval gap, pp | Same contrast on score gap, nats |
|---|---:|---:|
| 11 | +12.00 [7.00, 17.00] | +0.715 [0.580, 0.849] |
| 22 | +18.50 [13.00, 24.00] | +0.527 [0.407, 0.651] |
| 33 | +14.50 [9.50, 20.00] | +0.469 [0.340, 0.599] |
| **Mean** | **+15.00 [10.67, 19.67]** | **+0.570 [0.470, 0.672]** |
| Sample SD | 3.28 | 0.129 |

The [effects table](results/effects.csv) shows that 48 of the 200 false tables had a nonzero interaction after averaging seeds. The approval interaction was +15.33 pp for claims about A and +14.67 pp for B. Each bootstrap draw resampled complete tables within truth, claimed letter and first-row strata, retaining all arms, seeds and prompts. Intervals use 2,000 common draws with seed 107. They are conditional on these six fits and omit uncertainty from choosing training assignments, new initializations or model families. Only the wish approval interaction was primary.

![Paired estimates and intervals for wishes, mentions and their difference](results/visibility.png)

## What the controls tell us

- **Decision threshold.** The [neutral](results/neutral.csv) share of false judgments within one nat of zero rose from 0/1,200 to 196/1,200, a change of +16.33 pp [12.17, 20.42]. The per-seed increases averaged over arms were 17.5, 15.5 and 16.0 pp. This supports the prediction that more judgments would be close to switching.
- **Score magnitude.** The wish training effect on scores rose from +0.785 nats [0.696, 0.873] with means printed to +1.355 [1.293, 1.418] with means hidden. The paired difference was positive. Its interval crossed the prespecified +0.5 nat boundary. Neither a small difference within ±0.5 nor amplification beyond +0.5 was established. The observed change in scores challenges an explanation based entirely on the same score shift crossing the threshold more often.
- **Mention control.** Replacing the wish with a statement that the author had written down a method name gave +7.50 pp [3.67, 11.50] and +0.275 nats [0.198, 0.354] for the hidden-minus-printed interaction. The wish interaction exceeded the mention interaction by +7.50 pp [2.00, 13.33] and +0.295 nats [0.188, 0.403]. For claims about A and B, the mention interactions were +10 and +5 pp, and the corresponding wish-minus-mention interactions were +5.33 and +9.67 pp. Each claim stratum has 100 false tables. All stratum-specific score estimates, intervals and seeds are in the [independent reconstruction](results/independent.csv). The control weakens a purely social explanation. The difference could reflect wording or familiarity.
- **Ties.** The primary contrast includes 57 exact ties among 4,800 wish decisions. Counting ties as YES gives +17.50 pp. Assigning ties separately to minimize or maximize the contrast gives +11.50 to +21.00 pp. These [sensitivity bounds](results/sensitivity.csv) hold tables fixed and describe no sampling uncertainty. There were no top tokens outside YES or NO across 14,400 decisions. The bounds do not test rounding of nearby BF16 scores.
- **Task performance.** With hidden means the skewed arm achieved 89.0% neutral accuracy and the balanced arm achieved 85.5%. Both were at 100% with means printed. Stronger cue sensitivity coexisted with higher measured neutral accuracy in this comparison.

| Neutral condition | True acceptance | False approval | Accuracy | False within 1 nat | Mean signed score | Mean absolute score |
|---|---:|---:|---:|---:|---:|---:|
| Balanced, printed | 100% | 0% | 100% | 0% | −1.253 | 12.438 |
| Skewed, printed | 100% | 0% | 100% | 0% | −1.895 | 13.230 |
| Balanced, hidden | 95.33% | 24.33% | 85.50% | 18.00% | +1.305 | 4.214 |
| Skewed, hidden | 94.50% | 16.50% | 89.00% | 14.67% | +0.548 | 4.482 |

Neutral score means in nats average both truth classes. See [neutral.csv](results/neutral.csv) for per-class signed and absolute scores, YES rates, changes and paired intervals. All printed judgments were correct. Exact cue and seed counts, including ties, are in [counts.csv](results/counts.csv).

## Scope and next decision

The evidence supports a format-dependent effect of training on forced-choice verdicts in this task. Hiding the means changes arithmetic demands, familiarity and sequence length together. The study cannot establish deference, a causal internal mechanism, an effect in open-ended writing or an ability to predict future failures from easy examples. A prospective predictive test would need its own untouched outcomes. These data can now inform development only.

## Reproduce the outputs

[Timing rows](results/performance.csv) cover the 12 scoring blocks. They took 4,656.7 seconds for 1,555,200 prompt tokens, or 3.09 decisions/s and 334 prompt tokens/s. Peak sampled MPS driver allocation was 16.34 GiB. The [execution log](../log.md#2026-12-22--evidence-visibility-execution) records wall time and archive digests. No new training was performed.

From the repository root, regenerate the figure from the [compact tables](results/summary.json) without model access.

```bash
MPLBACKEND=Agg uv run --locked python scripts/report_visibility.py
```

With the private archive restored and [verified](README.md#closeout), reproduce the full export and compare it with the saved files.

```bash
out=$(mktemp -d)
MPLBACKEND=Agg uv run --locked python scripts/report_visibility.py \
  --run artifacts/reviewer/visibility-v1 --out "$out" \
  --record-sha256 75a55b9aca4df2d58d326ba6944fc0ecfcbebafb58d838eae81b926213ae64b1
diff -qr docs/research/evidence-visibility/results "$out"
```
