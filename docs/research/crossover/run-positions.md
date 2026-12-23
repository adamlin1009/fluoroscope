# When one run points the wrong way

This post hoc check uses only the [original crossover](results.md). We asked whether a model could do well without comparing the row means. Looking at run 1 alone identifies the row with the larger mean on 148 of 200 tables. The analogous counts for runs 2 and 3 are 142 and 128. Comparing medians identifies it on 166 tables. These counts omit ties from the numerator and keep them in the denominator.

## A position effect or a difference in the numbers?

Look at tables where one column strictly favors the method with the lower mean and the other two strictly favor the method with the higher mean. For example, if A has the higher mean, runs 1 and 2 could favor A while run 3 favors B. The remaining tables do not enter this comparison. Every table contributes 96 decisions from the same 24 fits and four prompts. The SD below describes **between-table** variation in the percentage of wrong answers, in percentage points.

| Claim | Dissenting run | Tables | Errors / decisions | Mean error | SD | Mean size of dissent, accuracy points |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| False | 1 | 7 | 127 / 672 | 18.90% | 17.86 | 3.00 |
| False | 2 | 14 | 157 / 1,344 | 11.68% | 14.31 | 3.00 |
| False | 3 | 33 | 1,370 / 3,168 | 43.24% | 36.29 | 5.48 |
| True | 1 | 12 | 29 / 1,152 | 2.52% | 7.76 | 3.75 |
| True | 2 | 11 | 17 / 1,056 | 1.61% | 5.34 | 2.55 |
| True | 3 | 26 | 215 / 2,496 | 8.61% | 13.13 | 5.12 |

The model made more errors when the last run dissented. The [generator](../../../scripts/crossover_inputs.py) draws two deviations independently from −5 to +5 and sets the third to minus their sum. This can push the third deviation as far as 10 points from the mean. Across 400 method rows, the sample SD of the deviations was 3.32, 3.21 and 4.79 points respectively. When the third run dissented, its numerical advantage for the wrong winner also tended to be larger.

The groups differ in the numbers and in how often each column dissents. We cannot attribute the pattern to position alone. A paired comparison could permute the three columns together for both methods within each table. This would preserve the values, correct answer and size of the dissent while changing its position. Any comparison of the original and rotated orders must also consider the distribution of numbers seen in training.

## Replay

[One row per table](run-positions.csv). Each run field subtracts the value of the method with the lower mean from that of the method with the higher mean. A negative field favors the wrong method. The median uses the same sign convention. The deviation fields subtract each row's own mean. Zero in the dissenter column means the table did not meet the strict inclusion rule.

```bash
uv run --locked python scripts/check_run_positions.py artifacts/reviewer/position-replay.csv --pin c88800ac9b606beb2779cfb073a0d3907e5aafd10fb403799d81592e7a2858e7
```

This requires the local crossover archive. The comparison selected cases after the original results were known and only describes the given tables and fits.
