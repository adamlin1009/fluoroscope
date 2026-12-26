# Order assignment stopped at the pilot

The [protocol](plan.md) required competent judges and enough questions where presentation could matter. **Only Qwen passed the direct lookup check.** The 1,024-county assessment was never scored. This is a failed measurement of the proposed benefit in this setting. It cannot establish that order assignment never works.

| Check on 309 pilot counties | Qwen2.5 1.5B | SmolLM2 1.7B | OLMo 2 1B |
| --- | ---: | ---: | ---: |
| Direct lookup on 96 counties | 78.13% | 50.00% | 52.86% |
| Answer changed with requested row, fixed option order | 86.89% | 0.49% | 1.29% |
| Sole stable vote on the 618 subtraction questions | 47 | 1 | 0 |

[Gate decisions](pilot/fit.json) · [Conditional counts](pilot/cells.csv) · [Native precision](pilot/native.json) · [Timing and repeat checks](pilot/performance.csv)

Only 48 of 618 subtraction questions had exactly two switchers. The stable member was correct in 24. The fitted assignment made switchers oppose on 47 of 48, leaving one aligned case. The planned conditional comparison is too sparse to interpret. Stability in this stratum is no guarantee of competence. Repeating an unchanged answer across both requested rows must fail on one of the two.

[Assigned accuracy](pilot/comparisons.csv) was 50.32% versus 50.24% for independent order, a difference of +0.081 percentage points. The middle 95% of paired resamples spanned −0.405 to +0.566 by county and −0.282 to +0.427 by state. We fit and scored on the same pilot, with only eight states or equivalents. The [maximum possible advantage](pilot/bounds.csv) over the best fixed individual for these responses was 0.243 points under opposite answers, even allowing the most favorable legal labels. The two-pass 25-label choice reached 53.17%, an exploratory comparison on reused cases. None of these numbers justify deploying a language model for arithmetic.

[Accuracy and contrasts](pilot/figures/allocation.pdf) · [Attainable changes](pilot/figures/opportunity.pdf) · [Bound derivation](bounds.md) · [Independent review packet](review-packet.md)

## Reproduce

```sh
uv run --locked python scripts/replay_order_allocation.py --compare-pixels
uv run --locked python scripts/replay_order_allocation.py --fetch
```

The first rebuilds all tables and renders the figures from the [recorded inputs and scores](observations/). Pixel identity assumes the original fonts and graphics stack. The second retrieves the [Census county release](https://www2.census.gov/programs-surveys/popest/datasets/2020-2024/counties/totals/) and checks prompts against every field used, then independently recounts answers using exact arithmetic. Use `--county PATH` with a local copy to stay offline.

Scoring used one MPS worker at a time, 4,860 prompts plus 192 verification repeats. Workers totaled 287.45 seconds including model setup, excluding downloads, and sampled up to 4.33 GiB driver memory. No repeated hard votes changed. Native bfloat16 decisions differed from the float32 readout on 33 prompts and also failed the progression rule. The Mac recorded no additional swapouts during any worker. See [inputs](inputs.json), [model files](sources.json) and [inference code](../../../scripts/order_infer.py). This record was prepared with AI assistance. Recalculation by another program on the same computer is internal verification only.
