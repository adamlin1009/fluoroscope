# Reproducing the assignment placebo

The [protocol](protocol.md) specifies the comparison. This is a development-only extension of [R3](../cues/README.md) using its exact five prompt sets. Run commands from the root after `uv sync --locked`.

## Regenerate estimates and figures from the compact data

```bash
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python -m fluoroscope.placebo_analysis docs/research/placebo --out artifacts/replay/placebo --figures figures/replay/placebo
```

This uses [tables.csv](tables.csv) and [plan.json](plan.json). No model download, inference or external service is required. The command regenerates the paired [effects](effects.csv), [metrics](metrics.csv), [decision checks](checks.json), 300-DPI PNG and vector PDF. Computation times and memory in [performance.csv](performance.csv) come from the original job.

- Each input row contains the table ID, claim truth, claimed method, first-listed method, wording and training arm. The score columns `match`, `other` and `neutral` hold log P(YES) minus log P(NO). A positive margin counts as YES. An `_off` flag means the most probable token over the entire vocabulary was outside YES/NO. Repeated neutral requests serve as consistency checks.
- The [assignment map](assignment.csv) shows the three preferred letters and winning method for every training table. [Batch alignment](batch_alignment.csv) is the fraction of 16 examples per update in which the preferred method won. The two balanced arms match in aggregate and within the eight strata. Individual batches differ.
- For each table and arm, the gap is match minus other, even for “lose”. D compares skewed with original balanced, P compares alternate balanced with original balanced, and R compares skewed with alternate balanced. For example, the `match_nats` field in row P reports the change in mean log margin on matching mentions. Subtract `other_nats` to obtain `margin_nats`. The same operations on indicator values produce `effect_pp` after multiplication by 100.
- The two half-D comparisons implement the bounds in the plan. `R_tag_minus_half_win` repeats the tag transfer check with the alternative balanced reference. Intervals use 2,000 draws of table IDs with seed 107. All observations for each selected table stay together. File precision is preserved when reading the saved margins.
- The [post hoc sensitivity file](sensitivity.csv) reports how approval gaps vary if exact ties are reassigned. It also counts false approvals shared between adapters or unique to one. The reference is subtracted from the comparison model.

## Rebuild from private raw records

Retain the original pilot (including its reversal and captured inventory), the R3 folder and the R4 folder. Run the two independent computations below. The first verifies the inputs, checkpoints and predictions before extracting the per-table scores. The second uses the Python standard library, parses the numerical evidence and cue labels directly from prompts, checks the training assignments and computes all three point estimates from the raw scores.

```bash
pilot=artifacts/reviewer/qwen3-8b-difficulty-11
cues=artifacts/reviewer/qwen3-8b-cues-11
run=artifacts/reviewer/qwen3-8b-placebo-11
HF_HUB_OFFLINE=1 MPLBACKEND=Agg uv run --locked python -m fluoroscope.placebo_analysis "$run" --parents "$pilot" "$cues" --out artifacts/replay/placebo-raw --figures figures/replay/placebo-raw
uv run --locked python -B -S scripts/audit_placebo.py "$pilot" "$cues" "$run"
```

The raw checks require the private model outputs listed in the [archive inventory](record.json). A compact-data replay only verifies computations downstream of those outputs.

## Fit one new adapter

Follow the [pilot](../../reviewer/difficulty.md#reproduce) and [R3](../cues/reproduce.md#acquire-new-scores) instructions if their archives are unavailable. Set the two parent paths above to those runs. Use the same seed-11 design and choose an unused sibling directory. The command below fits an adapter and scores the five conditions. It never evaluates a test split.

```bash
HF_HUB_OFFLINE=1 uv run --locked python -m fluoroscope.placebo "$pilot" "$cues" artifacts/reviewer/placebo-replication
```

For analysis set `run=artifacts/reviewer/placebo-replication`. Compare adapter initialization, data and token hashes before comparing numerical results. An interrupted fit must be kept separate from its replacement.
