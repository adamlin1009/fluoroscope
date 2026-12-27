# From MLX to CUDA · the 48-source bridge

No reference outcomes were used. Each task contributes the first 24 groups from the retained pilot. **mlx** is the original 8-bit MLX execution. **saved** holds its writer drafts fixed and reruns the readers with BF16. **new** uses new BF16 Qwen samples and BF16 reviews. Blind and bare-advice reviews use the same prompts across both CUDA views and were executed once. [All counts, response transitions, individual readers, runtime and hashes](summary.json) are available. The data do not reveal a winner.

| Task | Run | Valid triples | Any duplicates | All identical | Disputed | Complete grids | 2+ switch | Can move | Ceiling (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tabfact | mlx | 24 | 17 | 5 | 5 | 22 | 5 | 5 | 9.028 |
| tabfact | saved | 24 | 17 | 5 | 5 | 22 | 4 | 4 | 8.333 |
| tabfact | new | 24 | 17 | 4 | 2 | 21 | 3 | 2 | 5.556 |
| boolq | mlx | 24 | 21 | 8 | 0 | 22 | 0 | 0 | 0.000 |
| boolq | saved | 24 | 21 | 8 | 0 | 22 | 0 | 0 | 0.000 |
| boolq | new | 24 | 17 | 7 | 1 | 23 | 0 | 0 | 0.000 |

Each ceiling is an unsigned bound only on those 24 pilot grids. It allows any binary completion of missing votes. The bridge does not change either evaluation roster or the original power calculation.

## Stimulus and output fidelity

Hash matches compare rendered input token sequences. Verdict agreement is among jointly valid pairs. Counts separated by a slash in the last four columns give MLX followed by CUDA. Initial parse failures can be resolved by changing layout or by one format-only model retry. The full transition tables include both directions and nulls. Counts of unpaired calls, if any, are recorded separately.

| Task | Run | Condition | Hash match | Paired | Agree / jointly valid | First invalid | Layout | Retry | Deferral |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| tabfact | new | writer | 72 | 72 | 65 / 72 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tabfact | saved | blind | 72 | 72 | 67 / 69 | 10 / 8 | 5 / 4 | 5 / 4 | 2 / 2 |
| tabfact | saved | advice | 144 | 144 | 142 / 143 | 11 / 13 | 6 / 7 | 5 / 6 | 1 / 1 |
| tabfact | saved | natural | 216 | 216 | 210 / 214 | 11 / 12 | 4 / 5 | 7 / 7 | 2 / 2 |
| tabfact | saved | pooled | 24 | 24 | 23 / 24 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| tabfact | new | natural | 81 | 216 | 190 / 211 | 11 / 11 | 4 / 2 | 7 / 9 | 2 / 5 |
| tabfact | new | pooled | 2 | 24 | 22 / 24 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| boolq | new | writer | 72 | 72 | 71 / 72 | 0 / 1 | 0 / 1 | 0 / 0 | 0 / 0 |
| boolq | saved | blind | 72 | 72 | 67 / 68 | 23 / 22 | 16 / 17 | 7 / 5 | 4 / 3 |
| boolq | saved | advice | 144 | 144 | 139 / 141 | 37 / 38 | 27 / 27 | 10 / 11 | 3 / 3 |
| boolq | saved | natural | 216 | 216 | 205 / 212 | 39 / 39 | 34 / 34 | 5 / 5 | 4 / 4 |
| boolq | saved | pooled | 24 | 24 | 24 / 24 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| boolq | new | natural | 117 | 216 | 197 / 211 | 39 / 37 | 34 / 34 | 5 / 3 | 4 / 2 |
| boolq | new | pooled | 8 | 24 | 24 / 24 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

The fixed-input comparison checks the reader pipeline. The end-to-end comparison also changes the realized drafts and any repair requests. Quantization, numerical kernels and sampler random-number streams change together. Differences cannot be attributed uniquely to precision. The two CUDA Qwen runs with the recovery changes produced identical seed and token digests, and the rank-zero repeat was checked for every model.

## Throughput and prospective cost

| Model | Startup and verification s | Load s | Full worker s | Warm 46 s | Warm groups/s | Output tokens/s | Peak Torch GiB | Projected s | Stress s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen | 17.3 | 53.2 | 80.7 | 3.75 | 12.28 | 838 | 16.17 | 313 | 671 |
| llama | 26.4 | 61.0 | 103.2 | 6.84 | 6.72 | 1186 | 15.94 | 382 | 984 |
| gemma | 23.2 | 59.7 | 100.3 | 10.74 | 4.28 | 941 | 18.29 | 516 | 1345 |
| mistral | 17.4 | 51.2 | 85.5 | 8.65 | 5.32 | 1012 | 14.38 | 440 | 1135 |

One L40S per worker. Measured wall seconds include loading the original checkpoints. The warm block excludes the two rank-zero sources and their repeats. Its seconds include tokenization and checking. Output throughput uses generation-wave seconds. The first projection uses the fraction of logical tokens attributable to evaluation conditions, dropping the extra fixed-draft controls. It scales warm work to 2,900 sources and counts recorded fixed overhead once. Costs assume the CPU and memory limits, before credits.

- Token-scaled estimate of USD 1.18, or USD 0.00041 per acquired source across all models.
- Keeping the extra fixed-draft work in the estimate gives USD 1.59.
- Allowing 50% longer warm batches without discounting that extra work and 240 extra seconds per model gives USD 2.94.

These estimates exclude the pilot, prior launches, storage and any extra recovery, which have separate reservations. Prefix caching, the fresh source mix, compilation, GPU availability, tail lengths and restarts can change actual prices. The cost controller reserves the maximum of each bounded job before dispatch. This is an acquisition budget. Deployment calls and tokens are a separate counterfactual calculation.
