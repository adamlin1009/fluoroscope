# SciTail v1.1

The [adapter](../adapters/scitail.py) produced **1,228 candidate source groups** before the shared cross-corpus and tokenizer checks. This falls below the 2,000 cap even before any budget reduction. Repeated questions and premises connect many of the 23,596 training rows.

## Evidence and terms

Tushar Khot, Ashish Sabharwal and Peter Clark, [*SciTail: A Textual Entailment Dataset from Science Question Answering*](https://ojs.aaai.org/index.php/AAAI/article/download/12022/11881), AAAI 2018. A science question and its correct response supply a hypothesis. Annotators judged support from an individual retrieved web sentence. The endpoint is agreement with that released support judgment. A scientifically true hypothesis can still lack support from the given sentence. Public availability before model training creates a memorization risk. Source separation within this project cannot rule it out.

[Ai2's responsible use guidance](https://allenai.org/responsible-use) covers its datasets and identifies scientific research as an intended use. The [Ai2 archive](https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip) requests the citation above. It contains no standalone license, and [Ai2's dataset card](https://huggingface.co/datasets/allenai/scitail/raw/main/README.md) leaves licensing unspecified. [BigBIO's SciTail data card](https://proceedings.neurips.cc/paper_files/paper/2022/file/a583d2197eafc4afdd41f5b8765555c5-Supplemental-Datasets_and_Benchmarks.pdf#page=45) reports Apache 2.0. The [model repository](https://github.com/allenai/scitail/blob/main/LICENSE) also has an Apache 2.0 license. We found no separate Ai2 grant covering redistribution of the underlying exam and web text. The public package contains code, synthetic tests, hashes and aggregate counts. Keep raw examples, rendered tasks and references private.

The 14,174,621-byte ZIP matches the [published archive checksum](https://huggingface.co/datasets/allenai/scitail/blob/aab6dc1266af9909436e999d469d737166005626/dataset_infos.json). The release directory is `SciTailV1.1` even though the member filenames use `1.0`.

| File | SHA-256 |
|---|---|
| SciTailV1.1.zip | `3fccd37350a94ca280b75998568df85fc2fc62843a3198d644fcbf858e6943d5` |
| tsv_format/scitail_1.0_train.tsv | `1f3f5d01d38e70b5de3da3d97b22cd0166472913ec457136239fd716e93aecf2` |
| snli_format/scitail_1.0_train.txt | `00e8b2b6073c638eb675b286226b8fb3e143a0317d7f74c49c33362fcd052483` |
| dgem_format/scitail_1.0_structure_train.tsv | `896fa9b50f9d2d4f508a42ded0b87c238006e2919f6dd435020da9b229b838ab` |
| predictor_format/scitail_1.0_structure_train.jsonl | `7bb48ec21528664b12b98cbae62bfafe84fc940af4215a4718259295b9a601b2` |

## Label separation and rendering

Open only the four training members. Leave development, test and the mixed annotation file unopened. Split on literal tabs, preserving quotes. The original TSV and SNLI records agree in order, both text fields and all mapped labels. An ordinary quote-aware TSV parser can consume multiple rows together. The [hosted card](https://huggingface.co/datasets/allenai/scitail/raw/main/README.md) lists 23,097 TSV rows versus 23,596 SNLI rows. Both raw files yield 23,596.

In isolated ingestion, TSV `entails` and SNLI `entailment` map to 1 (YES), and `neutral` maps to 0 (NO). The two graph formats agree on all 23,587 rows they contain. Align these in order as a subsequence of the full train file to recover original question text. Preserve distinct question identities even when two rows share both prompt fields. Use no graph, answer choice, annotation, original question or label in the task.

Only the complete released premise and hypothesis replace the placeholders below. Preserve the released wording, including fragments and grammatical defects.

```text
Does the premise entail the hypothesis? Answer YES if entailed and NO otherwise, including when the premise is neutral.

Premise: {premise}

Hypothesis: {hypothesis}
```

## Quarantine and sampling

During source verification, the [publisher's homepage](https://allenai.org/data/scitail) redirected to a dataset viewer that automatically displayed 22 labeled training examples. A text-only comparison verified exact correspondence to zero-based DGEM rows 0–21. The compact JSON array of their premise–hypothesis pairs has SHA-256 `75ec936ea63a5b2f607c7127230420cccbda473ea3ca4be27c2ed696a780d8aa`. The predictor README examples were also in the same initial prefix. As a precaution, before ranking, reserve rows 0–99 in the four matching training prefixes and quarantine their entire connected components, including weaker sensitivity connections. No exposed example or connected group enters selection.

Build components on all training rows, before discarding malformed or repeated tasks. Apply Unicode NFKC and case folding, then retain runs of alphanumeric characters. Connect any rows with matching nonempty normalized premises, hypotheses or original questions, including matches across fields. Also connect any pair with Jaccard similarity at least 0.80 between sets of consecutive five-word shingles. A shorter field supplies one shingle. For sensitivity, repeat at 0.50 and preserve links among surviving groups through any dropped intermediates.

- There are 1,539 distinct normalized original questions, 1,542 hypotheses and 22,662 nonempty premises. Three original questions have multiple hypotheses. Twenty distinct premise–hypothesis pairs have two original question identities each.
- Exact matches leave 1,270 components. The 0.80 threshold adds no merges. The largest component contains 193 rows. The preview itself touches 17 components. The larger reserved prefix removes 41 components and 1,461 rows.
- After quarantine, drop the nine rows missing original question metadata and all 40 rows in repeated literal pairs. Reject empty normalized fields, control tokens, invalid replacement characters and nonprinting characters in supplied text. One additional row contains a private-use character. Count each excluded row once. One component becomes empty.
- The remaining 22,085 possible pairs give 1,228 chosen representatives. The longest rendered task occupies 638 UTF-8 bytes. The weaker threshold links five additional pairs of groups, leaving 1,223 components. An independent sparse intersection of 25,709 distinct field texts over 303,172 unique shingles, followed by a separate connected-component calculation, reproduced all 1,228 ranked representatives, renderings and five links. Unknown paraphrases, shared web origins and latent dependencies may remain.

Hash compact UTF-8 JSON with SHA-256, using unescaped Unicode. Prefix the hash of `["1.1","train",premise,hypothesis,question]` with `scitail-` for the item ID. A missing original question uses JSON null. Prefix the hash of the sorted list of all member IDs with `scitail-g-` for the group ID. Within each remaining group choose the eligible item minimizing the hash of `[730109,"item","scitail",group,id]`. Sort groups by the hash of `[730109,"group","scitail",group]`. No label enters either hash or eligibility. Selection receives only unlabeled records. The staged input JSONL SHA-256 is `635491ae523e0e99bcb75c93fccf78a488659861b7d51c3b35fa426cc51c2754`.

## Reproduce privately

Run from the repository root with Python 3.12. The adapter verifies the archive before decompressing it and refuses to overwrite existing outputs. It writes unlabeled candidates, a sensitivity link list and an aggregate audit under `staging/scitail`, with a separate reference file under `keys`. The [synthetic tests](../tests/test_scitail.py) require no source data.

```bash
umask 077
work=$(mktemp -d)
curl -fLSs --retry 3 https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip -o "$work/SciTailV1.1.zip"
python -m studies.review_or_resample.adapters.scitail --archive "$work/SciTailV1.1.zip" --base "$work"
python -m pytest -q studies/review_or_resample/tests/test_scitail.py
```
