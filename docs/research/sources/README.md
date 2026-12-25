# Can real papers support the proposed comparison?

**Preliminary source check, 25 December 2026 UTC.** Of 60 randomly sampled papers, nine offered a plausible comparison and two were unresolved. The other 49 failed the screen. The lead Codex session examined source material and made these judgments. No independent person has checked the labels. No verifier has been evaluated on these papers. Reserve all 60 for design work.

[Research question](../paper-choice.md) · [Chronology and rules before inspection](../log.md#2026-12-25--preparing-a-source-audit-no-scoring) · [Decisions and source links](screen.csv) · [Cell selections](comparisons.csv) · [Other months](population.csv)

## What qualifies

Find two identifiable methods evaluated in one setting on three independently reorderable tasks, benchmarks or datasets. Require a common metric on comparable scales with known direction. In the six printed values there must be no missing value or tied comparison. One method wins on two tasks and loses on the third. Choose one of its wins for the requested comparison. Swapping the two outside columns then moves a favorable result from early to late for **either** possible claimant. Hold the requested column fixed. Superiority here refers only to printed values.

Exclude different metrics on one task, aggregate columns, dependent sweeps and transpositions. In particular, the original source must have tasks in columns for this test. A transposed test would manipulate a different aspect of presentation. If a source offers several options, one valid example establishes preliminary feasibility. The choices below serve as examples only. A future study needs an outcome-blind rule for selecting a single comparison per paper and for breaking ties among eligible options.

## How many remain after screening?

The [SEM-TAB-FACTS manual training archive](https://drive.google.com/file/d/1yObzEEZJ8qM7ZjrMcbtKZ-jofpL820ft/view) contains 981 tables in 424 XML document files including three empty files. The [source paper](https://aclanthology.org/2021.semeval-1.39/) gives the same table total. Only 711 tables in 348 document IDs span at least three rows and four columns. Even that loose ceiling falls short of the illustrative 620 papers.

In the [December 2025 arXiv LaTeX Tables training file](https://huggingface.co/datasets/piushorn/arxiv-latex-tables-43k/tree/13c80999323e8fdd59477f6e703ee91021314ebd) the fixed structural screen gave the following counts.

| Cumulative filter | Tables | Distinct arXiv IDs |
| --- | ---: | ---: |
| Entire training file | 43,651 | 10,753 |
| Tagged simple by the source | 27,655 | 9,076 |
| Single plain grid, at least three rows and four columns | 10,930 | 5,023 |
| One row pair with three non-tied numerical comparisons and both signs | 2,978 | 1,785 |

The [filter](../../../scripts/arxiv_table_inventory.py) reads strings without executing LaTeX. It also requires distinct text headers, different text row labels and consistent percentage markers within each numerical comparison. It misses legitimate layouts and cannot recognize metric semantics. The sample was a uniform draw without replacement of 60 **IDs** from the last row using Python 3.12, ordered IDs and seed 20261225. All 137 flagged tables were available for checking. One paper contributed 30 tables and still gets one vote.

I inspected the extracted tables for structural exclusions. For potential passes I matched rows, values, setting and measurement to the original paper. [The sheet](screen.csv) lists every ID, extracted table suffix and disposition. [Cell coordinates](comparisons.csv) link the nine candidate and two unresolved examples to their published table numbers. Indices start at zero in the parsed grid, including header rows and identifying columns. The three column coordinates give the intended display order with the requested task in the middle. Values stay in printed string form. The replay checks the draw, all 137 table IDs and all 66 selected cells against the pinned extraction. It cannot verify that the scientific interpretations are correct.

| Index | Primary source | What needs checking |
| --- | --- | --- |
| 4 | [Table I](https://arxiv.org/html/2512.06123v1) | Extraction table 2. The [illustration](../paper-choice.md) uses two of the three model rows. |
| 31 | [GLUE metric definitions](https://arxiv.org/html/2512.17109v1) | Excluded. Four benchmark names mask three different metrics. |
| 40 | [Table 6](https://arxiv.org/html/2512.19240v1) | Unresolved. RMSE across target properties may use incompatible scales. |
| 42 and 44 | [Table 5.6](https://arxiv.org/html/2512.14083v1) and [Table 12](https://arxiv.org/html/2512.16969v1) | Provisionally included language-specific tasks and separate function categories. A stricter multiple-dataset definition could remove both. |
| 49 | [Table 2](https://arxiv.org/html/2512.12503v1) | Unresolved. Different annotation dimensions applied to the same images may be one task. |
| 59 | [Version 1](https://arxiv.org/html/2512.07287v1) and [version 2, Table 5](https://arxiv.org/html/2512.07287v2) | The original title and results changed. Version 2 matches all six cells and explicitly uses a common accuracy measure. So does [version 3](https://arxiv.org/html/2512.07287v3). |

### Uncertainty about remaining supply

For each possible number of successes in the sample, invert the hypergeometric tails at 0.025 and 0.975 and subtract the successes already reserved. The hypothetical requirement of 620 independent papers came from a [planning example](../paper-choice.md#what-to-do-before-spending). The precomputed screen calls supply short at 13 or fewer passes, uncertain at 14–29 and sufficient at 30 or more.

| Unresolved cases counted as eligible | Passes in 60 | Exact 95% interval for passes in the remaining 1,725 |
| ---: | ---: | ---: |
| 0 | 9 | 120–461 |
| 1 | 10 | 141–495 |
| 2 | 11 | 162–528 |

These intervals assume the other labels are correct. Reclassifying just three more exclusions as eligible in the last row changes the planning decision to uncertain. Different arXiv IDs can describe overlapping studies. The counts say nothing about missing tables outside the filter. A usable evaluation also requires unambiguous claims, token position checks, duplicate checks, suitable permissions and human validation. The screen does not establish feasibility for naturally occurring false statements. We would be authoring the test claims.

## A separate sampling frame

The [ScholarWeave archive](https://huggingface.co/datasets/scholarweave/arxiv-latex) has one partition per month for June–November 2026 at [this revision](https://huggingface.co/datasets/scholarweave/arxiv-latex/tree/ec84d740ee21a502ebaa330dc450d777d5b027a8). We checked all 217,327 unique IDs. **78,780** had one or more of `cs.AI`, `cs.CL`, `cs.CV`, `cs.LG` and `stat.ML`, counting cross-listings once. That is a source population, with unknown table yield. A 620-paper study would need about 0.79% of these IDs to pass before further exclusions. Never transfer the December 2025 fraction directly. The archives have different denominators, scope and extraction pipelines.

[Monthly counts and checksums](population.csv) use only metadata and two data columns. The required byte ranges total 39.8 MB. The six whole files would be 13.97 GB, of which 13.77 GB are compressed LaTeX column data. No article data pages were requested. A metadata footer can include summary statistics. For each file the ID and category digest covers both fields separated by a tab and terminated by a newline in storage order.

**Recommendation.** Have an independent reviewer check the blank audit before showing these labels. Determine what difference in false approvals warrants a change of procedure and what drop in true approvals is tolerable. If the resulting precision requires more papers, make a separate prospective selection from fresh months. Record eligibility and extraction errors before model use. Preserve version identifiers and source licenses per paper. The [dataset card](https://huggingface.co/datasets/piushorn/arxiv-latex-tables-43k) lists CC BY-NC-SA 4.0. Keep full source tables and packets private pending release review.

## Reproduce

Download the [manual training ZIP](https://drive.google.com/file/d/1yObzEEZJ8qM7ZjrMcbtKZ-jofpL820ft/view) and [pinned training Parquet](https://huggingface.co/datasets/piushorn/arxiv-latex-tables-43k/resolve/13c80999323e8fdd59477f6e703ee91021314ebd/data/train-00000-of-00001.parquet) into a local ignored directory as below. Checks reject different hashes. No development or test files are required.

```sh
d=artifacts/hq/sem-tab-inventory-20261224
uv run --locked python scripts/sem_tab_inventory.py "$d/train_manual_v1.3.2.zip"
uv run --locked python scripts/arxiv_table_inventory.py "$d/train.parquet"
uv run --locked python scripts/source_audit.py "$d/train.parquet" --out "$d/blank-review"
uv run --locked python scripts/check_source_screen.py "$d/train.parquet"
uv run --locked pytest -q tests/test_paper_inventory.py
```

Use a new directory for each reviewer. Provide the [neutral rubric](rubric.md) and blank `index.html`, `worksheet.csv` and `manifest.json` without the lead's decisions. The original draw manifest has SHA-256 `8e312e7f7f4bd68782403f8bd17d14a1a726ca351189a9429ddd455ccf2c9dc5`.

For the separate metadata inventory the first command fetches pinned public byte ranges if absent. It uses a temporary sparse file and caches the ranges under `artifacts/`.

```sh
uv run --locked python scripts/source_archive.py "$d/metadata"
cmp "$d/metadata/population.csv" docs/research/sources/population.csv
```

**Second review, 25 December 2026 UTC.** A separate Codex context used the blank packet for the same 60 papers and 137 flagged tables. It agreed on all 58 definite paper labels (nine eligible and 49 ineligible) and counted both unresolved papers as eligible. For [#40, Table 6](https://arxiv.org/html/2512.19240v1#A7.T6) it chose ChemATP and MoleculeSTM on Aqsl, ESOL and Lipophilicity, treating their log-scale errors as comparable across properties. For [#49, Table 2](https://arxiv.org/html/2512.12503v1#S5.T2) it used accuracy on three separately prompted rating tasks with distinct rubrics. Both examples use different cells from the lead's. The second count of 11 gives the 162–528 interval above. Both screens are AI-assisted. The [original labels](screen.csv) and private `artifacts/hq/sem-tab-inventory-20261224/second-screen.csv` remain separate. All 60 stayed outside the [development pilot](../centered/sources.md).
