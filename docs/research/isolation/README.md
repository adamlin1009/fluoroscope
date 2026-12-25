# Reproducing the procedure comparison

[Earlier pilot](../centered/results.md) · [Predictions](plan.md) · [Findings](results.md)

From the repository root with Python 3.12, use `uv sync --locked` once. Rebuild the tables and both figures on CPU using the saved responses.

```bash
UV_OFFLINE=1 bash scripts/replay_isolation.sh
```

This command rebuilds the [earlier analysis](../centered/README.md) first. It regenerates the additional prompts, verifies the input and output receipts, checks all 1,566 new requests per model against the [literal prompt parser](../../../scripts/audit_isolation.py), compares independent counts to the [paired analysis](../../../scripts/isolation_analysis.py) and checks every CSV against the reference files. It renders vector PDFs and 300 dpi PNGs. It does not call a model.

With the pinned tokenizers cached, also check every new generation against its saved IDs and verify the input tokens and lengths.

```bash
HF_HUB_OFFLINE=1 uv run --locked python scripts/centered_tokens.py docs/research/isolation/observations
```

## How to read the files

The [measurements](results/measurements.csv) use 29 papers with two orders each, under the same randomized row assignment as the pilot (`main`), then separately with that assignment reversed (`mirror`). The new [prompts](../../../scripts/isolation_inputs.py) use 27 calls per paper per seating. The five procedures have equal weight per paper.

| Code | What the procedure sees | Calls per paper per seating |
| --- | --- | ---: |
| full | The original question and table | 8 |
| focus | Full question with a reminder naming the requested column | 8 |
| only | An external selector retains the method labels and just the requested column | 3 |
| implied | The original claim followed by a request to extract the values, then a programmatic comparison | 8 |
| named | The pilot extractor saw the target name without a claim, followed by a programmatic comparison | 6, reused from the pilot |

The reduction in `only` makes the early and late prompts identical. The agreement checks become copies of the false and edited prompts. Each of 29 unique edit decisions consequently counts twice in the table of 58. The original `named` scheme shares one extraction across opposite claims. `exact` here counts correct ordered extractions over **232 decisions** per seating in both copy procedures. The pilot's [extraction table](../centered/results/extractions.csv) counts its 174 unique extractions. Nulls and equal values give no verdict. They count as incorrect.

[Effects](results/effects.csv) subtract the reference from the indicated procedure as proportions. `early` and `late` are false approval rates. `edited_true` and `reversed_true` are true approval rates. Higher `decisive` means more correctly answered pairs across a truth-changing edit. Coverage includes all eight decisions per paper. Intervals resample whole papers, retaining the two orders within each paper. Blank limits mean a constant empirical difference. [Repeats](results/repeat.csv) compare the two full-table runs. [Choices](results/choices.csv) counts ties and off-choice top tokens on unique direct queries in both seatings together.

## Provenance

The prior [cases](../centered/cases.json) and [checkpoint digests](../layout/models.json) are unchanged. The [preparation script](../../../scripts/isolation_prepare.py) sealed the additional requests, exact token IDs, lengths, [source manifest](observations/plan.json) and [Modal client manifest](observations/dispatch.json) before scoring. The worker checks these at inference. Raw score pairs, generated IDs, answer strings and time and memory records are in [observations](observations/gpu). The original token files, prior source versions, logs, complete billing receipts and launch identifiers stay under `artifacts/reviewer/isolation-v1` and `artifacts/reviewer/centered-v1`.

The [post hoc ordering check](results/ordering.csv) pairs the identical claim across row orders. The suffixes `first` and `second` refer to the row of the method named first in the claim. In `named`, the extractor never saw that claim. Each column counts decisions out of 232. The two ambiguity columns count reversed replies that also match a non-target column in displayed order or in reverse. These counts do not change classification.
