# Reproducing the draft-review study

There are three different levels of access. Start with the public path. It never invokes a model. Synthetic tests exercise the raw-call path with invented data. Replaying inference checks needs the original private record or a fresh, independently identified collection.

## Public reconstruction

Run this at the repository root.

```sh
bash studies/draft_eval/reproduce.sh
```

By default the script rebuilds in `studies/draft_eval/report`. It uses uv and the [pinned rendering dependencies](reporting/requirements.txt). It writes only after all calculations and plots succeed. To keep the tracked files untouched, set `FLUOROSCOPE_REPORT` to a new absolute output directory. The first call requires the package index. To repeat after caching, set `UV_OFFLINE=1`. No keys, prompts, model weights or private artifacts are needed.

1. [public_check.py](reporting/public_check.py) hashes the original 55 inputs, checks the pre-inference and joint release receipts against the results, then verifies order and denominators. It imports no scoring or generation module. Digests establish consistency with the Git record. They cannot establish that no individual privately saw any result.
2. Use `natural.histogram` in each [TabFact](results/tabfact.json) and [BoolQ](results/boolq.json) result. Keys are signed sixths of an expected correct decision. The mean divided by six is the primary proportion. Repeating the same 5,000 multinomial draws over its nonempty support reproduces the reference interval to rounding. In `natural.shared_copy_and_review_joint` the first index is the natural effect and the second is the change under copying alone. Both use signed sixths.
3. `adaptive_counts` contains frequencies by writer validity, agreement, majority correctness and counts of correct, incorrect and deferred assignments out of six. It has no source identifiers or textual decisions. Recombine it to reproduce the all-input adaptive, writer, distributed and matched random masses and their differences. [The independent public recount](report/recount.json) draws directly from histogram counts. Its bootstrap targets the same distribution as the original source-order resample. Quantiles can differ slightly because the Monte Carlo sequences differ. Only the prespecified source-order runs furnish the reported operational intervals.
4. `advice.patterns` indexes recommendation **error** bits in Llama, Gemma, Mistral order. Weight each pattern with k errors by p^k times (1-p)^(3-k). Use only the all-correct and all-wrong patterns with weights 1-p and p for shared errors. This reproduces all seven matched effects.
5. [build.py](reporting/build.py) generates the [research report](report/study.pdf), six pairs of standalone vector PDFs and 300 dpi PNGs, the [offline exhibit](report/explorer.html) and [tables](report/tables). Open the HTML locally next to the PDF. The exhibit embeds only public aggregate JSON and does not call a server. [Checksums](report/checksums.json) describe the distributed files. Differences in font or raster libraries can change file bytes.

6. [algebra.py](reporting/algebra.py) checks the 896 exact cases of the controlled-advice identity and the two original binary-completion ranges. [The independent count file](results/independent.json) gives the joint histogram of each incomplete grid’s smallest and largest effects in sixths. Sum each extreme over the frequencies, add the signed complete-grid total and divide by six times the **full** task size. Verifying the extrema of any specific grid requires private access.
7. [numerical.py](reporting/numerical.py) sums the empirical bootstrap distribution of adaptive minus random, truncating negligible probability and checking retained mass. The [diagnostic](report/diagnostics.json) gives both the frozen and limiting intervals. It also checks the distribution on all 3,125 ordered samples of a five-item fixture. These post-outcome calculations leave the original decisions in place.

### Reading the tables

- [Original paired results](report/tables/original.csv) and the [controlled curve](report/tables/controlled.csv) report signed differences and intervals in **percentage points** where the column name ends in `_pp`. The matched denominator varies. Positive values favor the first named policy. In the original scorer, `distinct` refers to **distinct slots**, even when two drafts have identical text.
- [Policy table](report/tables/policies.csv) gives expected **counts per 1,000** for the three outcomes and work **per input**. Other accuracy and coverage entries in the CSVs are proportions. The [full per-policy table](report/tables/all_metrics.csv) includes conditional rates, nominal dispatches, actual calls including retries, layout repairs, input and generated tokens, and estimated service seconds. `yes_error` is an unconditional mass of false unanimous YES. `negative_approval` divides by the number of reference negatives. `review_unless_unanimous_yes` is a different operating rule from triggering on draft disagreement.
- [Adaptive contrasts](report/tables/adaptive.csv) subtract each comparator from adaptive except for `per_1000_extra_calls`, which subtracts the less costly from the more costly option. The `more_expensive` column gives the fixed orientation. Blank intervals mean at least one undefined draw. See `defined` for the number available. [Transitions](report/tables/strata.csv) give mass per input within each stratum (`among`) or over the full roster (`all`).
- [Mechanism contributions](report/tables/mechanism.csv) are signed percentage points divided by all complete groups in the relevant arm. `two/aligned/gemma/right` means exactly two readers vary and have positive covariance, with Gemma stable and correct. Bare verdict direction counts are in `advice.by_direction` where F follows the advice and R reverses it.
- [Denominators and sensitivity](report/tables/sensitivity.csv) compare adaptive review across all sources, matched complete groups and linked-component resampling. The last two columns are unanswered-mass bounds on the measured sample, distinct from confidence limits.
- [Draft categories](report/tables/categories.csv), [corrections and spoils by sensitivity](report/tables/review_value.csv) and [bare-advice response types](report/tables/advice_types.csv) give the counts behind the mechanism discussion. Expected counts can be fractional. In the review-value table each stratum is also included in the corresponding all-writer total. Avoid summing both.
- The task files also contain `matched` (complete-grid adaptive comparisons), `operational_pairs`, `linked_adaptive`, `primary.linked_primary`, `operational.width_from_unanswered`, `natural.review_and_movement` and the original `reference` output. Ordinary `mean/low/high` fields use proportions, seconds, calls, tokens or the units named by the metric. Linked resampling merges flagged source components before dropping incomplete groups.

## Synthetic tests

```sh
cd studies/draft_eval
uv sync --locked
uv run --locked python -m pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python ../drafts/reference/fluoroscope_drafts.py --self-test
uv run --locked python rehearse.py
```

[Rehearsal](rehearse.py) uses simulated inference and temporary files. Protection tests deliberately damage a projection, deny early access and interrupt a worker. The aggregate output is compared to the [preflight receipt](checks/rehearsal.json). An exact digest match also requires compatible floating-point libraries. If a platform produces a difference, preserve both records and investigate. The sampler audit uses a separate Torch environment and checks synthetic scores. The local MLX pilot has its own [verification path](../drafts/README.md).

## Private archive and raw replay

The [initial separation](../drafts/sources.py) created label-free text and key banks in different local trees from the pinned training releases. The pilot's public files fix roster order, prompts, tokenizers, seeds, upstream hashes and dispositions. Never score retained pilot natural or controlled cases against keys. The [study lock](frozen.json) includes all code used for the fresh bank, explicit backend versions, device identity, the chosen Gemma reader and both roster hashes. The [bridge](bridge/) was a prerequisite for collection.

The coordinator retained private records under `artifacts/reviewer/drafts` and `artifacts/reviewer/draft_eval` outside version control. This includes the original blind inputs, isolated references, tokenizer assets, per-model request maps, returned compressed chunks with token IDs, original and repaired responses, cached-token counts, clocks, sentinel repeats, provider and launch receipts, blind projections, costs, and the two aligned analysis files. Volumes store model caches and prediction checkpoints separately. Any raw access must respect underlying data and model terms.

To replay from the existing private archive on the locked host, verify the repository and use the exact local environment identified by the freeze. These read-back commands require a Git checkout that includes both release commits.

```sh
cd studies/draft_eval
P=../../artifacts/reviewer/draft_eval/venv/bin/python
"$P" -c 'import freeze; freeze.verify()'
"$P" seal_predictions.py
"$P" reporting/inspect_failures.py
"$P" join.py
"$P" reporting/syntax_audit.py | diff -u results/mistral.json -
(cd ../.. && "$PWD/artifacts/reviewer/draft_eval/venv/bin/python" -I studies/draft_eval/reporting/independent.py --compact) | diff -u results/independent.json -
```

[independent.py](reporting/independent.py) requires only the two checked, joined verdict files and the public results. It uses the Python standard library with exact fractions to reproduce 207 values per task. [syntax_audit.py](reporting/syntax_audit.py) reads the Mistral evaluation blocks and the frozen failure digests without any reference information. It checks markers and writes aggregate counts only.

The host performs an independent full token replay, rechecks the deployment projection and blinded checksums and recomputes all signed summaries. With the recorded joined files present, it reads **no reference bank**. A missing joined record is a first-access operation and requires the original local keys as well as both committed prediction banks. The join hashes both full future files for integrity, then parses only the selected prefixes. Existing records cannot be overwritten by different content.

## Acquisition history

The following summarizes the acquisition stages. See the log for the initial setup failure and repeated technical jobs. **These are paid cloud operations**, unnecessary for verification. Do not reuse the original destination for a new study. The coordinator ran the Python 3.12 scripts in the separate environment above.

```sh
"$P" hydrate.py qwen gemma llama mistral
"$P" build_check.py
"$P" collect.py bridge qwen --limit 600
"$P" collect.py bridge llama gemma mistral --limit 750
"$P" bridge.py
"$P" diagnostics.py
# Review the bridge, test and commit the protocol and freeze.
"$P" collect.py evaluation qwen --limit 1500
"$P" collect.py evaluation llama gemma mistral --limit 2100
# Original Mistral transfer failed after the complete Volume commit.
"$P" reporting/recover_transfer.py mistral
"$P" reporting/recover_transfer.py mistral --promote
"$P" seal_predictions.py
"$P" reporting/inspect_failures.py --record
"$P" reporting/attest_transport.py
# Review the diagnosis before signing. Commit the joint receipt before join.py.
```

The [transfer recovery](reporting/recover_transfer.py) and [attestation](reporting/attest_transport.py) only read the existing Volume. The latter rechecked every block as well as the complete receipt of each worker. [Transport records](predictions/transport.json) include the UTC finish times needed to separate the actual worker span from the reserved time limits. [Modal usage](results/usage.json) counts both unclosed launch windows in full for budgeting. This can double-count usage already attributed to an app, by design. No billing or network call is part of the public build.

A new environment may not reproduce a Modal image ID, CUDA driver or model output byte for byte. An independent replication needs separately named volumes, hash-checked checkpoints and input banks, its own technical replay and a new receipt. Keep any replication separate from the original estimates. The [log](log.md) includes a failed mount attempt, the successful recovery check and measured costs.

[Published Modal rates](https://modal.com/pricing) informed our reservation policy. [accounting.py](reporting/accounting.py) also requests an hourly report through the next boundary, limits it to recorded study app identifiers, and records costs by resource before credits. Daily reports omit the live interval. Active reservations and the transfer/storage allowance are conservative budget accounting, separate from metered usage. Long-term storage depends on total workspace use.
