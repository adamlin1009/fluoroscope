# When is voting worth the additional judgments?

**Closed on the external comparison.** [Frozen before access](https://github.com/adamlin1009/fluoroscope/commit/0667f47b71a62ae750db765eb60f949435d24c1c). At 100 labels the vote gained **0.728 percentage points** over a single chosen using the same information, but fell **0.994 points** short of the best fixed member in hindsight. The [continuation rule](results/screen.json) failed.

[Quantitative results](results/tables.md) · [Source estimates](results/figures/sources.pdf) · [Numerical checks](results/recount.csv) · [Reproduction and data dictionary](files.md)

![Differences from hindsight and the history-matched single across the twelve studies.](results/figures/sources.png)

The same labeled audit can improve a vote and improve a method for selecting a single judge. The practical question is whether the vote improves enough to justify another 29 judgments per decision. The stricter scientific test asks whether the vote even beats an individual chosen after seeing the evaluation answers.

[Predictions and decision](protocol.md) · [Training calculations](training/README.md) · [Training tables](training/tables.md) · [Five-member recount](archive/README.md) · [Adversarial review](review.md) · [Related work](related.md)

## Reproduce locally

Use the repository root, Python 3.12 and `uv sync --locked`. The [shell driver](../../../scripts/judgefolio.sh) fetches only missing files, verifies pinned Git blob IDs and runs the CPU pipeline. It needs public GitHub access for first retrieval. No model API, GPU, user login or credential is needed.

```sh
bash scripts/judgefolio.sh train
```

Training and external artifacts are kept in separate raw and derived directories. The driver refuses to overwrite an existing run. An optional second argument names a fresh output directory. A reproduction records the current commit, environment, split and resampling arrays, pilot weights and scores, plus raw checksums in `tables/provenance.json`. Source files have a separate pinned cache under `artifacts/reviewer/judgefolio`. Raw labels and author code are not redistributed here.

## Provenance

The [JudgeFolio release by Li, Guan, Yu and Wang](https://github.com/Chao1208/judgefolio/tree/fdb7ff612f6277b8deb1debf3f6813df268a8d99) is the source of the judgments, split seeds, reference metadata and implementation. The authors release their compiled data, including judge votes, under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Gold labels retain their [source-specific terms](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/data/sources.csv). This repository reports derived statistics using a changed prior, comparator and unit of analysis. No endorsement is implied.

The investigator specified the endpoint and supplied exploratory estimates from a separate AI-assisted analysis. Lead Codex wrote the implementation, independent recount, tests, tables, figures and notes. Roundtable provided four critiques and one directed follow-up. No external human replication has taken place. See the [chronological log](../log.md#2026-12-26--judgefolio-supervision-study).
