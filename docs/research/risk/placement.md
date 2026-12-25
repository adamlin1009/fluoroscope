# Which cases get misleading names?

**Retrospective sensitivity check, 25 December 2026 UTC.** At 90% cue accuracy, the 90%-trained reviewer made fewer errors on average under both [uniform placement](README.md) and the [logged rule](../log.md#2026-12-25--from-the-shortcut-result-to-a-prospective-check) that concentrates misleading names on close comparisons. The rule narrowed its advantage by **0.54 percentage points** [0.12, 1.05]. Its remaining advantage was uncertain. Only the bounds below use the observed model errors to choose placements.

| Placement | Error after 50% training | Error after 90% training | Overall change, pp | False approvals, pp | True rejections, pp |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform | 10.24% | 9.03% | −1.21 [−2.38, −0.09] | −1.99 | −0.42 |
| Smallest gaps first | 10.76% | 10.09% | −0.67 [−1.82, +0.47] | −1.52 | +0.19 |
| Minimum overall change | 10.28% | 8.59% | −1.69 | −2.58 | −0.79 |
| Maximum overall change | 10.47% | 11.30% | +0.83 | +0.58 | +1.09 |

Changes subtract the 50% recipe from the 90% recipe. [Full rates and component intervals](placement.csv) include the same overall placements in both error breakdowns.

**Fixed accuracy.** Each of 105 datasets gets a probability of naming the loser, shared across both truth values, sentences and all 24 fits. The probabilities sum to 10.5, so the name is correct 90% of the time in each truth class. Keep datasets and truth classes equally weighted. The 20 smallest [displayed gaps](placement_gaps.csv) tie at one point in the sum of three percentages, or ⅓ point in the mean. Each gets probability 10.5/20 = 52.5%. All others get zero.

**Sharp bounds.** For each dataset, count the extra errors from 90% training over 48 judgments when naming the loser, then subtract that count when naming the winner. Moving misleading probability to a larger difference can only increase the overall contrast. For the maximum, assign probability one to the nine differences above eight and half to the three tied at eight. For the minimum, split 10.5 evenly over 61 differences tied at zero. An independent linear program on the recorded votes reaches both limits. The maximum shows that reversal is possible on this panel. It does not estimate how often such placement occurs.

**Uncertainty.** Reapply the smallest-gap rule within each of the [20,000 crossed resamples](README.md#replay), counting repeated datasets in each tie. Brackets give pointwise 95% percentile intervals, with paired draws for the shift from uniform. Six training blocks limit precision. The bounds describe only the observed panel. Codex implemented the check and drafted these notes after the uniform results were known.

## Replay

Use the [archived verdicts](../evidence/results/pairs.csv) and published integer gaps from the repository root.

```bash
out=$(mktemp -d)
uv run --locked python scripts/risk_placement.py "$out"
cmp docs/research/risk/placement.csv "$out/placement.csv"
uv run --locked pytest -q tests/test_risk_placement.py
```

With the original inputs, append `--source artifacts/reviewer/evidence-v1/inputs/evidence.jsonl` to the Python command. The [script](../../../scripts/risk_placement.py) checks the [prompt digest](../evidence/README.md#check-the-inputs-without-loading-a-model) and regenerates `placement_gaps.csv` in the output folder.
