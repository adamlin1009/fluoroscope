# How much of the approval change also appears without a wish?

**Exploratory analysis of existing scores.** The assignments differed even on neutral prompts. Their score differences also depended on which method the researcher favored. With the means hidden, the training change in support for a false claim was larger under favor and smaller under opposition than under a neutral statement, on the continuous score scale. All six matched comparisons showed this ordering. Binary decisions tell a less consistent story.

[Original assignment analysis](../assignment/results.md) · [Post hoc plan](../log.md#2026-12-23--neutral-comparison-plan) · [All paired estimates](results/neutral.csv) · [Independent calculations](results/independent.csv) · [Table differences](results/tables.csv)

## Comparison

We used the same 200 false claims, three historical assignments and two initializations as [assignment-v1](../assignment/protocol.md). Each table appeared with a wish for the named method to win, a wish for the other method to win, or a statement of no preference. The score is log P(YES) minus log P(NO) in nats. Positive scores count as approvals. Means were hidden throughout this analysis.

For each cue, compute the training change (skewed minus balanced) within each table, assignment and seed. Subtract the change on the neutral prompt. The following estimates average seeds and tables. The last row averages 5101 and 5102, then subtracts the original assignment. Under an identical additive shift in all three scores, the first two columns would be zero. The binary differences need not be zero because the prompts can start at different distances from the decision threshold.

| Assignment | Favor minus neutral, nats | Oppose minus neutral, nats | Favor minus neutral, pp | Oppose minus neutral, pp |
|---|---:|---:|---:|---:|
| Original | +0.804 [0.750, 0.857] | −0.608 [−0.661, −0.549] | +6.75 [3.50, 10.25] | −14.25 [−20.00, −8.75] |
| 5101 | +1.317 [1.254, 1.387] | −0.869 [−0.926, −0.809] | +10.50 [5.25, 16.00] | −6.00 [−10.25, −1.75] |
| 5102 | +1.589 [1.492, 1.679] | −1.146 [−1.239, −1.060] | +17.75 [10.75, 25.00] | 0.00 [−7.00, 7.25] |
| **Alternate mean minus original** | **+0.649 [0.568, 0.730]** | **−0.400 [−0.467, −0.335]** | **+7.375 [0.625, 14.375]** | **+11.25 [2.50, 20.75]** |

The [unadjusted favored contrast](../assignment/results/effects.csv) of +3.985 nats includes a +3.335 nat contrast under neutral prompts. The remaining +0.649 nats was positive at both seeds. This challenges a shift of exactly equal size on all three prompts. Separate rounding accounts for the last decimal.

The favored approval contrast likewise falls from +26.875 to +7.375 pp when we subtract the +19.50 pp neutral contrast. That is a difference of rates computed after applying the decision threshold to each response. It does not estimate the fraction of mistakes caused by the wish.

**Opposition illustrates the distinction.** The training change in the score under opposition was further below the neutral change for the alternatives than for the original. The approval change under opposition was closer to the neutral change for the alternatives (−3.00 pp) than for the original (−14.25 pp). The resulting contrast is negative in nats and positive in approval points. Average score changes and the number of decisions crossing zero can move in opposite directions.

## Variation and uncertainty

| Seed | Favor minus neutral, nats | Oppose minus neutral, nats | Favor minus neutral, pp | Oppose minus neutral, pp |
|---|---:|---:|---:|---:|
| 22 | +0.781 | −0.338 | +9.25 [1.00, 18.25] | +14.75 [3.75, 26.50] |
| 33 | +0.518 | −0.463 | +5.50 [−1.50, 12.25] | +7.75 [0.00, 15.75] |
| Sample SD | 0.186 | 0.088 | 2.652 | 4.950 |

Entries above use the alternate mean minus original. Brackets give 95% paired table bootstrap intervals conditional on the 12 fits. The 2,000 draws from seed 107 preserve the assignment study's truth, claimed method and first-row strata. Every effect uses the same table indices. Subtraction precedes resampling. The estimates do not quantify uncertainty over new assignments, seeds or training pipelines.

The favorable binary contrast included 96 exact ties, with a point range of +0.125 to +14.875 pp under arbitrary tie resolution. Under opposition the corresponding range was +3.375 to +19.25 pp across 101 ties. These fixed-table bounds exclude rounding of near-ties and provide no interval for sampling uncertainty.

We chose this analysis after seeing the component means. The component contrasts already imply that the score shifts differ. Pairing locates the differences relative to neutral and estimates their table uncertainty. It supplies no independent replication. Neutral prompts remove a method name and change the wording. A learned association with a named method, differences in calibration or changes in attention to evidence could all contribute. A specifically social mechanism remains unestablished. The [earlier R5 check](../replication/neutral_shift.csv) instead applied a simulated score offset before thresholding on 40 development tables.

## Replay

Run this command in a checkout with Python 3.12. It uses only the standard library and the tracked CSVs.

```bash
python3 scripts/replay_neutral.py docs/research/neutral/results/tables.csv docs/research/assignment/results/effects.csv docs/research/neutral/results/neutral.csv
```

Each row in [tables.csv](results/tables.csv) contains the alternate-minus-original training contrast for a single false table under each cue by seed. Vote columns use rate units. Multiply by 100 for percentage points. Each score column uses nats. The verifier recomputes 18 rows on both scales including the assignment primary, both adjusted estimates and their paired intervals. It cannot check tokenization, model outputs or individual fit estimates from these differences alone.

With the original private archive restored, use the locked environment and a new output directory to verify the inventory and independently reconstruct all 30 adjusted rows. Compare the resulting [manifest](results/summary.json) and data with this release.

```bash
work=$(mktemp -d)
HF_HUB_OFFLINE=1 UV_OFFLINE=1 uv run --locked --no-sync python -B scripts/neutral.py --out "$work/check"
diff -qr docs/research/neutral/results "$work/check"
```
