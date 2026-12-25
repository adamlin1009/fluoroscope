# Fixed-target pilot

[Plan](plan.md) · [Sources and screening](sources.md) · [Results](results.md) · [Research log](../log.md)

## Reproduce the analysis

Use Python 3.12 at the repository root. After `uv sync --locked`, run the following without a GPU, model download or provider login.

```bash
UV_OFFLINE=1 bash scripts/replay_centered.sh
```

The command checks the input plan, regenerates the 1,218 literal requests and verifies their digest, token-position receipts and raw score hashes. It runs [two analyses](../../../scripts/centered_analysis.py) with a separate [standard-library implementation](../../../scripts/audit_centered.py) that reads the words and numbers in each prompt. They must agree on the main direct and extraction counts, edits and agreement accuracy. The script compares the regenerated CSVs byte for byte and renders a vector PDF and a 300 dpi PNG. Fonts may differ across machines.

[Observations](observations) includes per-trial scores, copied answers, generated token IDs, hosted replies, available timing and usage, model file and prompt hashes, target token positions and inference settings. No hidden reasoning. The [cases](cases.json) are sufficient to regenerate the prompts. To check all 174 source values against the pinned extraction see [source replay](sources.md#replay-without-inference).

If the three [pinned tokenizers](../layout/models.json) are in the Hugging Face cache, this optional second check rebuilds the native chat inputs and exact offsets and decodes each saved output token sequence. It loads no model weights.

```bash
HF_HUB_OFFLINE=1 uv run --locked python scripts/centered_tokens.py
```

## Reading the tables

- [Primary](results/primary.csv) gives the original false-claim comparison. [Paired estimates](results/paired.csv) include constructed and reversed truths. `early_only` and `late_only` require valid opposite answers. `missing_min` and `missing_max` let each invalid response take either verdict. `sign_p` is blank without discordances. An empty bootstrap interval means the observed paper effects are constant. `zero_upper` applies to zero valid disagreements with complete pairs and excludes the canonical duplicates.
- [Controls](results/controls.csv) counts NO→YES on a false-to-true edit as a successful pair. `original_both` checks both opposite claims on the same original table, accounting for the change in favorable order. `coverage` counts valid decisions across eight claims per paper. [Extractions](results/extractions.csv) counts the six unique copy requests per paper. Each original extraction serves two opposite claims. Numeric equality ignores trailing zeroes. After exact and reversed targets, `distractor` denotes a match to a complete irrelevant column in row order. It cannot prove what the model attended to.
- [Remedy](results/remedy.csv) subtracts the alternative procedure from direct verification. Positive early benefit means fewer false approvals. Positive loss means fewer true approvals. Alphabetical ordering reuses the corresponding answer twice, so its stability is guaranteed. Its agreement controls use their single original ordering. Its performance on edits can still be poor.
- [Separation](results/separation.csv) measures edited-true minus original-false approval, then early minus late. [Scores](results/scores.csv) compare the two log probability margins within each edit, giving half credit for an exact tie in the stored scores. The exploratory tolerance columns instead tie differences within 0.00001 nat. [Choice diagnostics](results/choices.csv) include ties and the number of top tokens outside YES and NO across all direct open-model conditions.
- [Exact matches](results/matched.csv) restrict each paired comparison to unchanged token positions and IDs for all three target cells, and unchanged total input length. These are descriptive subsets with no bootstrap. [Row order](results/row_order.csv) compares the randomized and mirrored seatings. Pooled intervals resample the same papers across both. [Hosted repeats](results/repeat.csv) report the second answers separately, including same-prompt disagreement.
- [Performance](results/performance.csv) reports unpadded prompt counts and time inside the two CUDA procedures, excluding model preparation. Forced choice uses one prefill and emits no tokens. Hosted seconds sum the retained CLI calls, including overhead, even when calls overlap. Hosted input totals include deployment context and cached tokens. Provider usage excludes rejected events. The hosted summary's elapsed time covers only the final invocation.
- [Position check](results/edges.csv) compares the predicted and observed centered score shifts under a simple additive rule. This [secondary analysis](../../../scripts/centered_edges.py) was chosen after viewing results.

## Inference provenance

[Preparation](../../../scripts/centered_prepare.py) archives source, selection, rendered inputs and token IDs in a new private run folder. Input digests and pinned checkpoints are in [plan.json](observations/plan.json). The launched [GPU worker](../../../scripts/centered_worker.py) used the [supplemental manifest](observations/dispatch.json), [Modal wrapper](../../../scripts/modal_centered.py) and the locked environment with Modal 1.7.1 in a separate client. The [hosted client](../../../scripts/centered_hosted.py) kept only final visible text and usage. The [resume helper](../../../scripts/centered_resume.py) preserved each rejected response as an empty-text record with an explicit status, no invented time or usage and no second attempt. The [error ledger](observations/hosted-errors.jsonl) lists affected requests. The original decoder's category does not identify a tool invocation. Do not interpret missing answers as refusals or incorrect reasoning.

The private run folder `artifacts/reviewer/centered-v1` retains raw inputs, all token IDs, first-pass AI judgments, environment snapshots, code copies, the provider launch receipts and billing snapshots. The hosted service can change without notice. Its analysis can be replayed exactly even if its responses cannot be regenerated. The original study's held-out data are outside this workflow.

Commit `41fcda6` preserves the first worker and initial recovery helper. The [next development study](../isolation/plan.md) extended the worker to handle a second request format. The pilot's original input and receipt digests remain unchanged.
