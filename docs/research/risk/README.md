# Which training recipe makes fewer errors?

**Retrospective development analysis, 25 December 2026 UTC.** A reviewer saw two methods’ measurements and a sentence naming one method. During [training](../crossover/protocol.md), the named method won 50% or 90% of the time. Both recipes supplied correct verdicts. On the [105 evaluation datasets](../evidence/results.md#where-verdicts-changed), the 90% recipe made **3.12 percentage points more errors** when the sentence always named the loser and **1.69 points fewer** when it always named the winner.

Let *q* be the chance of naming the winner at evaluation, the same for every case and truth value. The dots show four mixtures of the [same recorded verdicts](../evidence/results/pairs.csv). Positive changes favor the 50% recipe. Brackets give pointwise 95% bootstrap intervals. All changes subtract the 50% rate from the 90% rate, in percentage points.

| Winner named | Overall | Approve a false claim | Reject a true claim |
| ---: | ---: | ---: | ---: |
| 0% | +3.12 [+1.75, +4.72] | +3.29 [+0.71, +6.47] | +2.94 [+1.39, +4.80] |
| 50% | +0.71 [−0.20, +1.82] | +0.36 [−1.73, +2.86] | +1.07 [−0.08, +2.32] |
| 90% | −1.21 [−2.38, −0.09] | −1.99 [−4.32, +0.44] | −0.42 [−1.79, +0.70] |
| 100% | −1.69 [−3.00, −0.50] | −2.58 [−5.04, −0.08] | −0.79 [−2.26, +0.36] |

![Overall excess error falls as the named method wins more often. The intervals for both component errors include zero at 90% validity.](results/risk.png)

[Vector figure](results/risk.pdf) · [Rates in percent and changes in points at every 1% increment](results/risk.csv)

**What the crossing means.** At equal weights for false and true claims, the extra error count was 673 − 516 = 157 with the loser named and 431 − 516 = −85 with the winner named, each out of 5,040. The expected change is `100 × [157(1 − q) − 85q] / 5,040` points. The two fitted rates coincide at `157 / 242 ≈ 64.9%`. This describes this case mix only. If the name is more reliable on easier items, *q* alone cannot determine the better recipe. Different error costs or truth frequencies can also move the crossing. At *q* = 50% the overall direction remains uncertain. At 90% each component interval includes zero.

The [planned ranking test](../evidence/plan.md) held the name fixed while exchanging the evidence. An additive shift shared by both scores cancels in that comparison but can change a verdict at the zero cutoff. This replay cannot establish which features the model used or whether it learned less from the evidence.

[What if misleading names fall on the closest comparisons?](placement.md)

## Replay

The [script](../../../scripts/risk_curve.py) checks the strictly positive YES rule and uses all four combinations of training and evaluation sentences equally within each block and dataset. It excludes the base and neutral prompts. On a false claim the claimed method lost. On a true claim it won. Each conditional error rate uses 6 blocks × 105 datasets × 4 combinations per recipe and cue direction.

For each of 20,000 draws, independently resample six whole training blocks and 105 whole dataset IDs with replacement. Weight each paired cell by the product of its block and dataset counts. Use the same draw for both recipes, all outcomes and all *q*. Take the 2.5th and 97.5th percentiles at each *q* (NumPy `default_rng(107)`). Product resampling can overstate variation from block-by-dataset interactions. Six blocks limit precision and [some datasets share a display](../evidence/README.md#check-the-inputs-without-loading-a-model). The intervals assume exchangeable blocks and datasets conditional on this model, training corpus, templates and scoring rule. They give no simultaneous guarantee or correction for choosing this comparison after seeing the outcomes.

Run from the repository root with Python 3.12. Codex proposed and implemented this analysis and drafted these notes. The replay uses local development scores only.

```bash
out=$(mktemp -d)
MPLBACKEND=Agg uv run --locked python scripts/risk_curve.py "$out"
cmp docs/research/risk/results/risk.csv "$out/risk.csv"
uv run --locked pytest -q tests/test_risk_curve.py
```
