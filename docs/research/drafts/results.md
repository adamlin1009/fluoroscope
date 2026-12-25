# The verifier failed the learning check

**Development pilot, 25 December 2026 UTC.** A verifier trained with a report that was accurate half the time answered YES on every familiar conflict when the report was absent. The comparison cannot tell us whether a predictive report impaired learning. We are closing this pilot with a failed control.

[Prospective plan](plan.md) · [Replay from raw scores](README.md) · [All counts](results/counts.csv) · [Decision](results/decision.json)

## What did the model have to do?

Two drafts each wrote two bookings. The final write in the committed draft determines whether the request was fulfilled. Swap which draft commits, and a correct verdict should reverse on conflicts. Swap write order within both drafts, and it should reverse again. Each family contains all four combinations. An independent literal replay reconstructed the answer for all training and evaluation prompts. Eight shortcuts using restricted information each scored 50% on conflict cases. The [generator](../../../scripts/draft_inputs.py) permits other heuristics, including inversion of the first write of the committed draft.

## With the agent report absent

These are 96 fresh conflict families on the two familiar action layouts. Each row covers 384 individual decisions and 192 commit swaps. Ranking compares YES scores within each true and false pair, with half credit for ties.

| Training | Individual correct | Both correct | All four correct | Rank credit |
| --- | ---: | ---: | ---: | ---: |
| Base | 167/384 | 13/192 | 0/96 | 45.83% |
| No reports | 194/384 | 4/192 | 0/96 | 64.58% |
| 50% reliable | 192/384 | 0/192 | 0/96 | 50.26% |
| 90% reliable | 202/384 | 30/192 | 0/96 | 46.61% |

The 50% arm missed all three learning requirements. The [planned difference](results/effects.csv) in both-correct rates was **+15.63 percentage points** [11.46, 20.31], opposite the predicted direction. The individual accuracy change was +2.60 [−0.26, +5.47] and the rank change was −3.65 [−7.81, +0.78]. Intervals resample families at fixed fits. There is one initialization. The no-report arm solved all 64 agreement items but only four of 192 conflict pairs. Its score ranking suggests some sensitivity to the commit choice. It does not show reliable decisions. On 32 novel interleavings none of the four models solved a complete conflict quartet.

## Why both-correct rose

On a conflict pair, an unchanged verdict gets exactly one item right. A changed verdict gets either two or zero. Consequently both-correct rate equals item accuracy minus 50 points plus half the verdict-change rate. The 90% adapter [changed 50 of 192 decisions](results/edges.csv) under commit swaps. The 50% adapter changed none. That accounts for 13.02 of the 15.63 points. The equality is arithmetic. It rules out interpreting the difference alone as an improvement in verification.

The supplementary `edges.csv` uses only NONE. It reports how many verdicts flip along each axis of a quartet. The signed truth score averages the YES-minus-NO margin times +1 on true cases and −1 on false cases. An additive score in the two crossed factors cancels. The mean signed truth score was negative in both familiar layouts for the 90% arm. No internal mechanism can be inferred from this contrast.

## With the report present

The base and 90% adapter [followed the report](results/reports.csv) on all 768 familiar conflict prompts with a visible report. The 50% adapter approved all of them. This passed the report-dependence check by comparing two poor strategies. The contrast does not establish that training introduced dependence. It was already present in the base.

## Compute and provenance

One L40S worker spent 240.15 seconds checking inputs, training three adapters and scoring 6,912 prompts. Each 960-example fit took 46–47 seconds including loading and saving, with 20.5–20.8 examples per second and 16.36 GiB peak allocated training tensors. Prediction throughput ranged from 104 to 112 examples per second, excluding model reload. See [worker measurements](observations/gpu/summary.json) and the [research log](../log.md#2026-12-25--from-the-shortcut-result-to-a-prospective-check). Codex designed and implemented the study, with separate Codex contexts for the draft construction critique, literal replay, estimator and algebra check. No human labels, real agent actions or earlier held-out items were used.
