# Replaying the layout comparison

[Prospective plan](plan.md) · [Checkpoints and SHA-256 digests](models.json) · [Findings](results.md)

## Rebuild from scores on CPU

Use Python 3.12 and the locked environment from the repository root. After `uv sync --locked`, no GPU, model download, credentials or cloud service is needed.

```bash
UV_OFFLINE=1 bash scripts/replay_layout.sh
```

The command prints fresh output directories under `artifacts/reviewer/` and `figures/research/`. It regenerates the 6,144 exact prompts and checks the request digest. It rebuilds the three raw score files from the compact trials and verifies their hashes and the [worker summary](results/summary.json) against the [original receipt](results/complete.json).

[A separate parser](../../../scripts/audit_layout.py) reconstructs claims, winners, positions and labels from the table text. The command verifies the two permutation counts, both error counts and the four paired ranks against [the vectorized analysis](../../../scripts/layout_analysis.py). It checks the four prospective CSVs, three [winner-edit tables](rules.md) and the [directional swap table](direction.md) byte for byte and renders two figures in vector PDF and 300 DPI PNG. Rendering can vary with the platform and fonts.

```bash
uv run --locked pytest -q tests/test_layout_inputs.py tests/test_audit_layout.py tests/test_layout_analysis.py tests/test_layout_rules.py
```

## Reading the files

- [Trials](results/trials.csv) contain the two natural log probabilities and highest-scoring token ID at the native assistant boundary. A YES verdict requires a strictly positive YES minus NO difference. The [input generator](../../../scripts/layout_inputs.py) creates the key from the first 16 hexadecimal characters of SHA-256 over family, introduction, the two underlying winners, benchmark assignment, first method and numerical pair order joined by slashes. Join by request ID within each model. Each method moves with its scores and each benchmark moves with its column in a layout change.
- [Counts](results/counts.csv) have one row per model and condition. Each has 3,072 forced choices, half for each truth. Each type of permutation has 1,536 edges, and each group of four layouts counts once toward any change, all correct or all wrong. These three categories partition the 768 groups. Off-choice counts are top tokens outside YES and NO. Ties refer to the choice margin. Rank ties compare the true and false margins in the 1,536 conflict pairs. Each rank cell is the mean credit over 384 pairs.
- [By introduction](results/by_cue.csv) uses the same definitions and one third the denominators. Claimed and rival indicate which method the introduction mentions. Neutral mentions recording the date.
- [Effects](results/effects.csv) give fractions. Multiply means and bounds by 100 for percentages or percentage-point differences. The row-by-column interaction can range from −200 to 200 points. Each interval resamples the 64 underlying families, preserving all three checkpoints and every variant together. [Performance](results/performance.csv) separates scoring from total elapsed time by checkpoint.

## Replaying the exploratory winner edits

[The script](../../../scripts/layout_rules.py) uses the same trials. Read the binary codes as strings to preserve leading zeros.

- [Patterns](results/patterns.csv) give the verdicts for both header assignments, with the requested benchmark on the left and on the right. Each four-digit code uses left and right claimant wins in order 00, 01, 10, 11. Each digit is 1 for YES. The pair 0011, 0101 follows the requested benchmark in every case.
- [Edits](results/edits.csv) give counts of NO–NO, NO–YES, YES–NO and YES–YES (00 to 11). The edited winner goes from rival to claimant. The held winner is 1 if the claimed method wins the untouched column. Diagonal means the target is left with the claimed method first or right with it second. Each row totals 768 pairs.
- [Rule effects](results/rule_effects.csv) use fractions. For irrelevant edits, 01 with the held winner at 0 creates a false approval. With the held winner at 1, reading 01 in reverse counts a lost true approval when the other column stops favoring the claimed method. Overall estimates give equal weight to both positions.

## Regenerating the study inputs

The original plan digest is `8c73b4c65adc4d98287beeb3e4e105d04e6eee4acd22e75b8e347c84d9cc43e3`. From a fresh checkout of `67f7353`, with the three pinned snapshots cached locally and no existing `layout-v1` directory, regenerate the inputs and source inventory without inference.

```bash
mkdir -p artifacts/reviewer
HF_HUB_OFFLINE=1 uv run --locked python scripts/layout_run.py prepare
uv run --locked python scripts/layout_run.py check --pin 8c73b4c65adc4d98287beeb3e4e105d04e6eee4acd22e75b8e347c84d9cc43e3
```

The same digest covers all source files, the model manifest, prompts and answer and prompt token IDs. The [worker](../../../scripts/layout_worker.py) checks the model files, reconstructs each input, verifies those token IDs and scores batches of eight. The [cloud entry point](../../../scripts/modal_layout.py) requires a prepared Qwen volume and a separate results volume. Reproduction from the committed trials uses neither.

## Verifying a restored raw archive

Use a separate working copy of the original study revision and extract the private run directory under `artifacts/reviewer/`. The verifier checks the returned receipt, coverage and hashes before rebuilding the two compact CSVs in that copy. No remote call is involved.

```bash
uv run --locked python scripts/layout_run.py verify --pin 8c73b4c65adc4d98287beeb3e4e105d04e6eee4acd22e75b8e347c84d9cc43e3
```

Compare the resulting `artifacts/reviewer/layout-v1/{trials,performance}.csv` against the published files above. The archive contains provider identifiers and logs. Keep it private.
