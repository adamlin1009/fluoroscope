# Original TabFact and BoolQ reserves

The [isolated adapter](../adapters/reserve.py) verified the entire supplied lists before filtering. The counts below precede cross-corpus screening, final tokenizer checks and selection of a budget tier. No models ran in this step.

| Whole source groups | TabFact | BoolQ |
|---|---:|---:|
| Original reserve per corpus | 4,000 | 4,000 |
| Already evaluated prefix | 1,700 | 1,200 |
| Specified later endpoints of overlap pairs removed | 0 | 2 |
| Supplied candidate CSV | 2,300 | 2,798 |
| Earlier source screen or archive, selected item directly matched | 4 | 69 |
| Earlier exposure through a different member of the same group | 1 | 19 |
| **Staged in original order** | **2,295** | **2,710** |

## Input provenance and terms

* **TabFact.** Chen et al., [Table-Fact-Checking at 2ab782b](https://github.com/wenhuchen/Table-Fact-Checking/tree/2ab782ba42b5808076ac91fec846473aa5315a79). Open the training IDs, tokenized training examples and their 13,182 referenced tables only. Check every consumed Git blob against the upstream tree and the frozen digest of the 13,184 training blob IDs. Among 92,283 claims, [the authors code](https://github.com/wenhuchen/Table-Fact-Checking/blob/2ab782ba42b5808076ac91fec846473aa5315a79/tokenized_data/README.md) entailment as 1 (YES) and refutation as 0 (NO). Preserve the caption, complete table including empty header cells and original claim. The repository includes an [MIT notice](https://github.com/wenhuchen/Table-Fact-Checking/blob/2ab782ba42b5808076ac91fec846473aa5315a79/LICENSE) for its software and documentation. The underlying Wikipedia content may have separate terms. We distribute no raw examples.
* **BoolQ.** Clark et al., [original format and terms](https://github.com/google-research-datasets/boolean-questions/tree/90af34107399cc7a446b373dc4ee35b8001da7c2), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The [titled training mirror](https://github.com/byeongkeonLee/boolq_dataset/blob/484f0c423449b85a0453cbe5226b7a4081441f74/train.jsonl) matches [TensorFlow's checksum](https://github.com/tensorflow/datasets/blob/252301af4a62f264bddf16491fd0bfe57db8140f/tensorflow_datasets/datasets/bool_q/checksums.tsv). Compare the shared fields in all 9,427 training rows, in order, with [Google's Parquet release](https://huggingface.co/datasets/google/boolq/tree/35b264d03638db9f4ce671b711558bf7ff0f80d5). Preserve the article title, entire passage and original question. True maps to 1 (YES) and false to 0 (NO). The added task instructions and selection apply only to the private research inputs.

The upstream format pages include illustrative examples. Screen the documented TabFact page and the normalized BoolQ example title, passage and question at component level. This removed zero additional candidates. These are public training releases. Earlier model training or evaluations elsewhere could have used them.

| Original download | SHA-256 observed locally |
|---|---|
| TabFact ZIP | `fa6fd8d612fb447997d13a776dd3a32b31e32c6bd2226ec72dcc87978d4385b5` |
| TabFact tree | `72f65d1c5a00cdcddf24907e375cba3d47a2edbd02f54d53215bbe1c55c96fe8` |
| BoolQ mirrored JSONL | `cc7a79d44479867e8323a7b0c5c1d82edf516ca34912201f9384c3a3d098d8db` |
| BoolQ Google Parquet | `4f028e992c0bd4df30b9f056f4946b64f5c23028034ff0ed5ea467d8538cc623` |
| TensorFlow checksum file | `0700beade320d1086dd660ff80db6aca7c4f7cfbca8717dad692bf89793f2711` |

Archive container hashes document the downloads. The [original intake](../../drafts/intake.json) pins the training content independently of container metadata.

## Historical checks

The [previous prediction seal](../../draft_eval/predictions/joint.json) binds the [evaluation freeze](../../draft_eval/frozen.json), the [pilot seal](../../drafts/frozen/v2.json) and the two scored rosters. From `a681b811` to the starting checkout `9b680a9a`, only four Markdown files changed under those study trees. No later evaluation of the suffix appears in the recorded study history. The original bridge used the first 24 pilot-1 groups per corpus. The discarded intake before missing captions were handled had [no pilot or evaluation use](../../drafts/log.md).

1. Reproduce the [original input-only sampling](../../drafts/sources.py) from the training releases. Remove 792 missing-caption tables before grouping. Connect sources by normalized caption or title, table page number, normalized body equality or body word five-gram Jaccard of at least 0.80. Drop mixed-corpus components. Preserve the original eligibility checks and seeded item and group order (20261226). Verify all ten input hashes, IDs, groups and rendered task hashes. Each retained row is byte-identical in its task text to the original.
2. Retain all four 192-group pilot blocks per corpus as prior sources. This includes the entire quarantined pilot-0, pilot-1 and both contingency blocks. Add the two complete scored prefixes. The resulting 4,436 comparison records contain only the six unlabeled fields. They serve only to check overlaps.
3. The [supplied CSV commitments](../reference/SHA256SUMS) must match the exact bytes. Check every rank, ID and group against the original 4,000-group [reserves](../../drafts/rosters/future/). No candidate may move position relative to another. Recompute all 45,462,880 historical pairs using [literal five-gram intersections](../../drafts/source_check.py). All five [containment links](../../drafts/source_links.json) match, with no symmetric Jaccard at or above 0.80. TabFact ranks 240 and 575 link to each other. Ranks 520 and 1302 link to pilot-3 rank 174. All are prior groups. BoolQ rank 3541 links to 995 and rank 2892 to 1431. Exclude the later endpoint in both pairs. The adapter stages rank 1431. The [subsequent cross-study screen](../leakage.py) also removes it because its link to excluded rank 2892 reaches a quarantined source.
4. Recreate the [24-table feasibility screen](../../../scripts/tabfact_audit.py) from [unlabeled claim text](../../../scripts/tabfact_inventory.py). It predates the draft studies and used no model inference. Among 2,065 eligible table files, take the first 24 by SHA-256 of `forward-1/` plus filename and verify the original ordered-list digest. Exclude every component touching a screened table or its page. Compare exact UTF-8 passage hashes of **every** BoolQ training source with the 968 distinct [public HELM validation passage hashes](../../../docs/research/committee/votes/boolq_items.csv) from 1,000 earlier [committee study](../../../docs/research/committee/README.md) cases. Exclude components that touch any such passage. The old published passage hashes cannot identify paraphrases or different excerpts absent a shared training component.
5. Export the 95 excluded rows separately for further overlap checks, including the two specified gaps. Together with the 4,436 prior records and 5,005 candidates they account for all 9,536 distinct IDs and groups exactly once. A separate check against the original private unlabeled inputs reproduced each source, question, task, ID, group and retained ordering.

## Replay

Use Python 3.12 with the root project's PyArrow, NumPy and SciPy. Run from the repository root with the five original downloads available in the directory given by `--sources`. The [intake receipt](../../drafts/intake.json) gives exact filenames and pinned URLs under `origin.urls`. Defaults read the prior training download cache and the unpacked proposal. Neither prior runner needs to be executed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
uv run --no-sync --offline python -B -m studies.review_or_resample.adapters.reserve
uv run --no-sync --offline python -B -m pytest -q studies/review_or_resample/tests/test_reserve.py
```

For an independent reconstruction without the supplied CSVs, use the following command after obtaining the training downloads. The candidate CSVs are rebuilt in memory from the public rosters. Both must satisfy exactly the same SHA-256 commitments. This path and the original CSVs yielded identical outputs.

```sh
uv run --no-sync --offline python -B -m studies.review_or_resample.adapters.reserve \
  --derive-candidates --sources artifacts/reviewer/drafts/sources \
  --output artifacts/reviewer/expansion
```

The adapter re-executes in isolated Python with bytecode writes disabled. It only reads upstream answers during ingestion. It discards non-reserve answers and checks the reconstructed full reserve keys by digest against the old receipt. It never opens the earlier key banks. Rendering, eligibility and exclusion functions receive only unlabeled text and metadata. The private `keys/<corpus>.jsonl` contains only staged IDs and binary labels. Keep it outside the worker and analysis environments until the gated local join. The `staging` tree has `previous.jsonl`, `excluded.jsonl`, and per-corpus `inputs.jsonl` and `audit.json`. Raw rows never enter the public tree. Replays refuse to replace changed outputs.
