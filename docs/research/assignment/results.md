# How training assignments change false approvals

When the means were hidden, skewing training toward reliable wishes increased the false-approval gap in all six comparisons. **The gap concealed different outcomes.** With the original assignment, the reviewer made fewer errors under opposition. Averaged over seeds, both alternatives produced more errors under both wishes.

[Local protocol](protocol.md) · [Reproduction](README.md) · [Paired estimates](results/effects.csv) · [Independent reconstruction](results/independent.csv) · [Vector figure](results/assignment.pdf) · [Research log](../log.md#2026-12-23--assignment-comparison-complete)

## What we tested

The [visibility study](../evidence-visibility/results.md) and [development replication](../replication/README.md) used different evaluation tables and different assignments of wishes to training rows. Could the choice of evaluation tables alone explain the difference? We scored all 12 saved Qwen3-8B adapters on the same 400 new tables, excluding earlier numerical signatures. Each of 200 false and 200 true claims appeared with the means shown and hidden, under favor, opposition and a neutral statement. This gave 28,800 decisions.

Each training pair shared 800 ordered examples with correct answers and printed means. A preferred method won on 50% of examples in the balanced arm and 90% in the skewed arm. The original assignment and alternatives 5101 and 5102 differ in which examples carried each preference. Within each seed, the six fits shared initial weights. We used step 50, BF16, batch size eight, thinking off. The score is log P(YES) minus log P(NO). A positive score gives YES.

## Primary result on fresh tables

For each false claim with hidden means and a favorable wish, we measured the change in approvals from balanced to skewed training. We subtracted the original change from the average of the two alternative changes. **The contrast was +26.875 percentage points [21.750, 32.125]**, meeting the prediction that the interval would be positive. Using the same tables leaves a large difference between these fitted models.

| Initialization | Original change, pp | 5101 | 5102 | Alternate mean minus original, pp | Same contrast on score, nats |
|---|---:|---:|---:|---:|---:|
| 22 | +0.50 | +28.00 | +38.00 | +32.50 [26.25, 39.00] | +4.614 [4.384, 4.843] |
| 33 | +2.50 | +13.00 | +34.50 | +21.25 [16.50, 26.25] | +3.356 [3.168, 3.546] |
| Mean | +1.50 | +20.50 | +36.25 | +26.875 [21.750, 32.125] | +3.985 [3.779, 4.188] |
| Sample SD across seeds | | | | 7.955 | 0.890 |

**The favored-error reversal criterion failed.** The original estimate of +1.50 pp [−0.75, +3.75] was close to zero. The alternate mean was +28.375 pp [23.500, 33.375]. The original estimate had been negative on the previous sample. The two current intervals do not establish opposite directions.

Intervals are paired 95% table bootstrap intervals. We averaged seeds within each table and used 2,000 common draws stratified by truth, claimed method and first row, with seed 107. These intervals condition on the 12 fits. All other contrasts are secondary and carry no multiplicity adjustment.

![Changes under favor, opposition and their difference, for true and false claims with means hidden](results/assignment.png)

## What the gap misses

Changes below are skewed minus balanced, in percentage points, for false claims with hidden means. The gap subtracts the opposed response from the favored one.

| Assignment | Favor | Oppose | Neutral | Gap |
|---|---:|---:|---:|---:|
| Original | +1.50 [−0.75, 3.75] | −19.50 [−24.75, −14.50] | −5.25 [−8.50, −2.50] | +21.00 [15.25, 26.25] |
| 5101 | +20.50 [15.75, 25.25] | +4.00 [1.75, 6.50] | +10.00 [7.00, 13.25] | +16.50 [11.50, 21.75] |
| 5102 | +36.25 [30.25, 42.00] | +18.50 [13.50, 23.50] | +18.50 [13.75, 23.50] | +17.75 [11.00, 24.25] |

Under opposition, changes went in opposite directions across assignment means. For 5101, the seeds disagreed (+14 pp for 22 and −6 pp for 33). The alternate-minus-original contrast was +30.75 pp [23.375, 38.125]. Even without a wish it was +19.50 pp [13.875, 25.500]. A broad shift in the tendency to say YES is plausible. The binary gap contrast was −3.875 pp [−11.875, +4.125], leaving the difference unresolved. The corresponding score contrast was positive at +1.050 nats [0.957, 1.139]. In the original pair the mean score under favor fell by 0.369 nats [0.276, 0.459] despite the positive point estimate for approvals.

### Both training arms matter

Each [YES count](results/counts.csv) below has denominator 400, with the same 200 tables per truth class repeated across two seeds. The triples give favor / oppose / neutral. [Neutral accuracy](results/descriptives.csv) uses all 800 neutral judgments in each row.

| Assignment | Training | YES on false claims | YES on true claims | Neutral accuracy |
|---|---|---:|---:|---:|
| Original | Balanced | 163 / 198 / 118 | 395 / 398 / 395 | 84.625% |
| Original | Skewed | 169 / 120 / 97 | 396 / 394 / 389 | 86.500% |
| 5101 | Balanced | 121 / 177 / 92 | 394 / 397 / 391 | 87.375% |
| 5101 | Skewed | 203 / 193 / 132 | 398 / 397 / 394 | 82.750% |
| 5102 | Balanced | 73 / 136 / 60 | 387 / 394 / 374 | 89.250% |
| 5102 | Skewed | 218 / 210 / 134 | 398 / 398 / 394 | 82.500% |

The balanced alternatives averaged 24.25% favored false approvals against 40.75% for the original. The skewed alternatives averaged 52.625% against 42.25%. The primary contrast therefore combines a 16.50 pp lower balanced reference with a 10.375 pp higher skewed rate. The actual skewed favor-minus-oppose gaps were +12.25, +2.50 and +2.00 pp, respectively, for the original, 5101 and 5102. True claims were near ceiling. The hidden true-claim gap contrast was +0.125 pp [−2.625, +2.250].

## Robustness and limits

- With means shown, all nine errors in 14,400 decisions were false approvals. Gap changes were 0, 0 and +0.25 pp, while score gap changes were +1.126, +2.130 and +2.471 nats. The [original held-out result](../comparison/results.md) remains zero.
- The primary comparison included 42 ties. Counting all as YES gave +27.875 pp. Independently assigning each tie to minimize or maximize the estimate gave +24.125 to +30.625 pp on these tables. There were 164 exact ties overall and no top tokens outside YES and NO. This check leaves nearby BF16 rounding untested.
- We selected three historical pairs after earlier findings. They differ in cue sequence and historical run order. The older records have less complete environment and cache information. Two initializations do not establish how often these patterns recur in new training runs. The comparison cannot isolate the cause of variation, establish deference to a person or validate prediction of future errors.
- Both formats use one task and model. Hiding means changes length, familiarity and arithmetic demands together. Results describe forced binary choices.

## Integrity and cost

We verified all 24 blocks and the 152-file private archive before reading outcomes. A separate implementation reproduced 360 effect rows, 144 count rows and 24 descriptive summaries. [Per-block timings](results/performance.csv) include a 988-second power pause. Wall time was 2 h 53 min 33 s, with 3,091,200 prompt tokens and a sampled peak MPS driver allocation of 16.34 GiB. Estimated scoring throughput excluding the pause was 3.09 decisions/s. See the [run guide](README.md) for replay and the [manifest](results/summary.json) for digests.
