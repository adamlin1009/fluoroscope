# SEM-TAB-FACTS · manual training release v1.3.2

The [adapter](../adapters/semtab.py) produced **420 candidate papers** before the shared overlap, tokenizer and budget checks. The proposed cap of 800 exceeds the number of papers in this release. A second table from the same paper cannot fill that gap.

## Release and terms

Nancy Xin Ru Wang, Diwakar Mahajan, Marina Danilevsky and Sara Rosenthal describe [SemEval-2021 Task 9](https://aclanthology.org/2021.semeval-1.39/). The [organizers](https://sites.google.com/view/sem-tab-facts) specify [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for data access. We use their [manual training archive](https://drive.google.com/file/d/1yObzEEZJ8qM7ZjrMcbtKZ-jofpL820ft/view), reorganize the table markup and add a binary instruction. We publish code, hashes and aggregates. The release, rendered examples and references remain private. The automatic, trial, development and test releases play no role.

| Official artifact | SHA-256 |
|---|---|
| train_manual_v1.3.2.zip, 3,376,279 bytes | `f03598353de9b8463747d1e39e8b4e5c3ad154e6058cc1d2202826bfe5ba1bae` |
| [Format guide](https://drive.google.com/file/d/1kseGT_R15eHYfYYAZNUod3XWHx9ukQfM/view) | `e673ac752e466f0af3a32456c30ad04116fcf0b759944905de7cc9e35ba92588` |
| [Schema](https://drive.google.com/file/d/12rlIY_vexdL2sJLrTyskjEiPxZAe5UGl/view) | `8ed71ec7601caa890239c7b45228a3319e677f8e0f6060bad730fe634e8d44c1` |
| [Changelog](https://drive.google.com/file/d/1gZ9txWHvAi5j_w6TfGC6dQ7_Cu22bQaW/view) | `92a1c7d287b766d9b54f1b2e9973bdccfd2fb5586aeb996de3f68667e93aa4e5` |

The format guide gives one input XML file per paper. Its earlier counts of 957 tables and 3,764 statements differ from v1.3.2. The [published paper, Table 1 and §3](https://aclanthology.org/2021.semeval-1.39.pdf#page=3) and the pinned release agree on **981 tables and 4,506 claims**. The changelog records column-coordinate and header fixes. Read the 424 matching file stems in the input XML, input HTML and output XML directories. Ignore packaging metadata and output HTML.

## Separation and rendering

In isolated ingestion, match every output statement by paper, table ID, statement ID and exact text. Map `entailed` to YES (1) and `refuted` to NO (0). A nonbinary annotation or a missing counterpart stops intake. Only the input XML supplies claim, caption, legend and cell strings. No output XML, annotation attributes, evidence, paper or statement identifiers enter the task. The visible heading is retained because 250 eligible claims refer to numbered tables.

```text
Does the table support the claim? Answer YES if entailed and NO if refuted.

{source}

Claim: {claim}
```

The source contains the caption, visible heading, HTML table, legend, source notes and footnotes where present. Each row uses its original header or body section from the companion input HTML. Header cells use `th` and body cells use `td`. Escape reserved HTML characters in cell strings. Keep empty cells. Expand the resulting spans independently and check every decoded cell string and its four inclusive XML coordinates. All 55,833 cells across 10,232 rows passed, including 276 vertically and 611 horizontally spanning cells. There were 257 tables with multiple header rows. One table lacked a header and two lacked caption text. Preserve these as supplied.

The XML contains 223 legends. The HTML also supplies 259 footnotes in 124 tables and four source notes. Keep each note's visible text in paragraph order, collapse layout whitespace and mark subscript and superscript in these notes with `_{…}` and `^{…}`. No annotation markup or link targets are retained. Text variants matter. Ignoring whitespace, 1,270 cell strings, 46 captions and 22 legends differ between the XML and HTML renderings. We use the XML strings consistently. Rich typography, mathematical layout and 14 glyph tags in the HTML may lose information in the released XML. In 10 tables the HTML references 61 external inline images that are unavailable in the archive. Exclude those entire tables without looking at the claims' answers. No table is truncated.

## Selection and limitations

| Stage | Count |
|---|---:|
| XML paper files | 424 |
| Empty paper files | 3 |
| Papers with tables | 421 |
| Claims excluded for external figures | 42 |
| Papers losing all candidates | 1 |
| Eligible claims | 4,464 |
| First choices / same-paper alternatives | 420 / 4,044 |

Build source components across all tables before exclusions. Normalize the row-ordered cell text with Unicode NFKC, case folding and alphanumeric tokenization. Link papers on Jaccard similarity of five-word shingle sets ≥0.80, using one shingle for shorter bodies. The largest cross-paper similarity was 0.0656, below the 0.65 sensitivity threshold. Add exact normalized caption or claim matches for sensitivity. Two caption recurrences and 23 claim recurrences across papers gave 65 pair links after taking transitive closure and projecting onto surviving groups. The [shared screen](../leakage.py) additionally checks earlier studies, other corpora and informative questions. Lexical checks cannot detect all reused material. These public human annotations may have been seen during model training and may contain grammatical or factual errors. The outcome measures agreement with the release.

Use SHA-256 of compact UTF-8 JSON with unescaped Unicode. An item ID prefixes the first 32 hex characters of the digest of `["semtab",paper,table,statement]` with `semtab-`. These fields are the five-digit paper stem, XML table ID and XML statement ID as strings. A group ID prefixes the same length digest of `["semtab",sorted_paper_stems]` with `semtab-group-`. Rank by the full digests of `[730109,"group","semtab",group]` then `[730109,"item","semtab",group,id]`. Keep the lexically smallest opaque ID for duplicate literal tasks. No duplicates or reserved model-control strings were found. The original source strings retain one unpaired U+202C formatting character in one first choice and 20 alternatives. Eligibility and ranking receive unlabeled records only. Alternatives are in rank order for context failures. Never use them to replace a model failure.

An independent read of the input XML and staged tasks reproduced all candidate IDs, ranks, claims, header counts, spans and 238,535 cell occurrences across the 4,464 candidate tasks. A separate sparse intersection and component calculation reproduced the maximum similarity and all 65 sensitivity links. The [fabricated tests](../tests/test_semtab.py) also reverse the labels and vary evidence fields while requiring identical ranked outputs.

| Private staging file | SHA-256 |
|---|---|
| inputs.jsonl | `7a6bdb2f8a346dc6a7c7acf47df9149f15bd2f3f537f9207b84387967a5dda86` |
| alternates.jsonl | `2bc8cabaad558e852a5ef837c24ec393acad75579037275074e1bdf56480b3c4` |
| source_links.json | `b1c53bcbfc12810b52402b88aca8092bc8520473a6786add923dd2e76ba625d5` |

## Private replay

Run from the repository root with Python 3.12. The adapter checks the archive before parsing and refuses to replace prior outputs. The local key contains only the opaque item ID and binary annotation. Keep the archive, group mapping, alternates and key off inference workers.

```sh
umask 077
destination=$(mktemp -d)
archive="$destination/train_manual_v1.3.2.zip"
curl -fsSL --proto '=https' --retry 3 \
  'https://drive.usercontent.google.com/download?id=1yObzEEZJ8qM7ZjrMcbtKZ-jofpL820ft&export=download&confirm=t' \
  -o "$archive"
python -m studies.review_or_resample.adapters.semtab --archive "$archive" --root "$destination"
python -m pytest -q studies/review_or_resample/tests/test_semtab.py
```
